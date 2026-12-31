"""What a point costs: its cycles, its resources and the clock it reaches, computed from its structure (hardware.py).

Every number is a property of the technology or of one hardware block: the cycles of a memory request, the LUTs of an
adder, the delay of a path. tests/results/README.md says how each was obtained; tests/factorflow/test_results.py
measures the error of the predictions against what was built.
"""
from __future__ import annotations

import functools
import math

from boards import BOARDS
from boards.alveo_u55c import CLOCK_MAX, CLOCK_STEP, CORE_VOLTS, N_SLR, core_milliamps
from targets.rowsplit import flow as F_
from targets.rowsplit.hardware import (AFEED_PACK, ADDS_PER_COL, DRAIN_MIN_ADDERS, FIFO_DEPTH, LANES, MULS_PER_COL,
                                       STREAM_LAST_W, afeed_k, bundles_of, drain_acc_word,
                                       drain_beat, drain_inputs, groups_of, hw_channels, hw_layer, input_pixels, is_chain,
                                       group_dsps, is_flow, knob, layer_dims, lean_drain, link_words, positions, writer_step,
                                       group_modules, merge_word, out_cols, output_words, port_word, column_positions, columns, drains_of,
                                       pieces, halved, stored_pixels, sums_in_blocks, turns, port_beats, weight_feeders, load_beats,
                                       shared_ports, zero_pass)

DEFAULT_BOARD = "alveo-u55c"

# ============================================================================ cycles
ROUND_LATENCY_NS = 263.5       # a read request to the HBM and back
HOST_START_US, HOST_ADDRESS_US = 2.0, 0.35      # the host: a start written into the kernel's registers and its end read there; and an address
# ---- the feeders. A request costs the memory's latency and:
LOADER_ROUND = {1: 2.0, 2: 9.01, 4: 17.0}       # activation feeder with "unaligned" memories, by the beats of a request
LOADER_SINGLE = 5.0            # the others: a request of one beat; a longer one, each of its beats, and each step of the
LOADER_START, LOADER_BEAT, LOADER_STEP = 4.0, 3.0, 1.0         # loop that loads them, which takes one beat of a port or several
WFEED_BEAT = 2.0               # weight feeder, requests of one beat
WFEED_LINE, WFEED_HIT, WFEED_PASS = 2.0, 3.0, 2.0       # longer requests: a request, each of its beats, each pass
# ---- a port that is read as two streams: requests follow each other, so only the first one waits for the memory. Then a beat a cycle,
MEMORY_BEATS = 203.0           # and at most so many million a second: 13 GB/s, what a port of the HBM gives in sequence
STREAM_LOAD, STREAM_WFEED = 1.0, 2.0   # cycles besides one a beat: of an iteration of the loop that stores the input; of a feeder's pass
# Cycles a streamed position, by the positions of one iteration of the activation feeder
AFEED_RATE = {8: 1.191474, 14: 1.0897817, 28: 1.054}
AFEED_RATE_TWO_ROWS = 1.1088889        # linear positions, two rows of odd length an iteration
AFEED_RATE_FLOW = 1.0
# ---- the compute group: cycles besides one a position, for each block of W and at the head of each pass (where the
# weights of a column take one more)
BLOCK_CYCLES = {"nested": 3, "nd": 1, "flow": 0}
PASS_CYCLES = {"nested": 1.0, "nd": 3.0}
LINK_WORD_CYCLES = 1.0         # each word of a block after the first
CHAIN_BLOCK_CYCLES = 2.0       # a block that also pops the sums of the group before
CHAIN_START_CYCLES, CHAIN_HOP_CYCLES = 20.0, 12.0       # the second group starts, and each later one ends, so much later
# ---- the drains
DRAIN_ADDER_EFFICIENCY = 0.7911392      # additions a cycle that an adder of the shipped drain does
DRAIN1_BEAT, DRAIN1_POSITION = 4.54, 0.177      # shipped, one input: cycles a beat, and a position of it
NARROW_DRAIN_WORD = {128: 7.04, 160: 9.10}      # shipped, words of so many bits from 8 inputs: cycles a word
NARROW_DRAIN_LEVEL = 2.00      # ... for each level of the adder tree more or less (2 levels at least)
NARROW_POP = (-2.00, 2.99)     # ... of which not left to the adders: for each block, for each word
LEAN_WRITE_CYCLES = 1.0        # an output beat written during the last pass
FLOW_WRITE_CYCLES, FLOW_GROUP_CYCLES = 2.0, 3.0         # the same in the flow drain; the end of an output-channel group
WRITE_BEAT, WRITE_ITERATION = 2.0, 2.0          # the writer: a state to pop a beat, one to store it, and two for an iteration of its loop
STREAM_ENDS = 20.0             # ... whose ports are streams: from the start to the first request, and from the last confirmation to the end
ONE_STATE_CYCLES = 26.0        # with groups and drains of one state: the way of a position from its feeder to the outputs' port
WRITE_LATENCY_NS, WRITE_STATES = 340.0, 4.7     # a write to the HBM and its confirmation; the writer's own cycles around it


def afeed_rate(k: int) -> float:
    """Cycles a position when an iteration streams k: linear in 1/k between the values known, and beyond them."""
    pts = sorted(AFEED_RATE.items())
    (k0, r0), (k1, r1) = pts[:2] if k <= pts[1][0] else pts[-2:]
    return r1 + (r0 - r1) * (1 / k - 1 / k1) / (1 / k0 - 1 / k1)


def weight_beat_cycles(p: dict, tm: float, port_cycles: float = 1.0) -> float:
    """Cycles a weight beat of one feeder: one request at a time, each `wline` beats long; tm: the memory's latency. As a stream
    the beats come one after the other, each in the port_cycles that the memory needs; a feeder that deals them out to several
    groups takes two cycles more for a pass."""
    if knob(p, "port_streams"):
        return max(port_cycles, 1 + STREAM_WFEED * (weight_feeders(p) and not knob(p, "one_state_ports")) / (group_modules(p) // p["p_w"] * p["cols"]))
    line = p["wline"]
    if line == 1:
        return WFEED_BEAT + tm
    beats_a_pass = group_modules(p) // p["p_w"] * p["cols"]
    return WFEED_HIT + WFEED_PASS / beats_a_pass + (WFEED_LINE + tm) / line


def narrow_word_cycles(bits: int, inputs: int) -> float:
    levels = max(2, math.ceil(math.log2(inputs)))
    return NARROW_DRAIN_WORD[bits] + NARROW_DRAIN_LEVEL * (levels - 3)


def drain_cycles(p: dict, n_pos: int, passes: int) -> float:
    """Cycles a drain needs for a pass; `passes` of them make a group of output channels, and share its last writes."""
    beats, out_beats = n_pos // drain_beat(p), output_words(p, n_pos)[1]
    body, inputs = knob(p, "drain_body"), drain_inputs(p)
    if knob(p, "one_state"):
        return n_pos
    if body == "flow":             # with a memory port of streams it writes a word in every iteration, and never stops for one
        return n_pos + (FLOW_WRITE_CYCLES * (not knob(p, "port_streams")) * out_beats + FLOW_GROUP_CYCLES) / passes
    if body == "lean":
        return beats * lean_drain(p)["beat_cycles"] + (LEAN_WRITE_CYCLES * out_beats / passes if p["stream_last"] else 0.0)
    bits, words = link_words(p)
    if words > 1:
        return beats * narrow_word_cycles(bits, inputs)
    # with more inputs it gets the adders that let it keep pace (drain_adders)
    return beats * (DRAIN1_BEAT + DRAIN1_POSITION * drain_beat(p)) if inputs == 1 else 0.0


def drain_adders(p: dict, n_pos: int, pass_t: float) -> int:
    """The adders of a drain: every group's sum of every position, within a pass."""
    body = knob(p, "drain_body")
    if body == "flow":
        return 0 if knob(p, "fused_sum") else 2 * p["groups"]
    if body == "lean":
        return lean_drain(p)["units"]
    words = link_words(p)[1]
    pops = n_pos // p["block_W"] * (NARROW_POP[0] + NARROW_POP[1] * words) if words > 1 else 0.0
    return max(DRAIN_MIN_ADDERS, math.ceil(drain_inputs(p) * n_pos / ((pass_t - pops) * DRAIN_ADDER_EFFICIENCY) - 1e-9))


def main_cycles(n_comp, n_load, n_w_own, prefetch, larger=max) -> tuple:
    """(the weight path's cycles, the cycles of the main part): the passes follow the input's load; the weight feeders
    run ahead of them by at most their FIFOs, so a load longer than that holds them too. Works on arrays."""
    n_w = n_w_own + larger(0.0, n_load - prefetch)
    return n_w, larger(n_comp + n_load, n_w)


def pixels_between(p: dict, wl: dict, chunks: int) -> int:
    """The beats of pixels that come between the weights of a memory port."""
    return port_beats(p, wl, chunks) if knob(p, "one_state_ports") and shared_ports(p) else 0


def late_passes(p: dict, wl: dict, pass_t: float, port_cycles: float) -> float:
    """Cycles that the passes of a design with one_state_ports are late because their weights and pixels come while they run, one a cycle at best."""
    M, C, P, Q, R, S = layer_dims(wl)
    _, ppg, nch, (_, rg, sg) = groups_of(layer_dims(wl), p["groups"], knob(p, "split"))
    n, row = positions(p, wl), Q + S - 1
    weights = p["cols"] * max(group_modules(p) // p["p_w"] * port_cycles, pieces(p, wl)["weights"])         # of a pass: a beat for each group in turn
    chunk = input_pixels(p, wl) * port_cycles
    first = ((n - 1) // Q * row + (n - 1) % Q + (rg - 1) * row + sg) * port_cycles                          # up to the last pixel of a chunk's first pass
    if shared_ports(p):       # a chunk's pixels lie between the weights of its first pass and those of the next, and both must be there in time
        need = max(first, chunk + weights) - pass_t                 # how long before a chunk's first pass its weights must have come
        left = ppg // nch * (pass_t - weights) - chunk              # what the passes of a chunk leave free: by so much the port runs ahead of them,
        held = (FIFO_DEPTH // p["cols"] + 1) * pass_t - p["cols"]   # until the groups' FIFOs are full
        return weights + max(0.0, need) + (nch - 1) * max(0.0, -left, need - held)
    return max(weights, first - pass_t, (nch - 1) * chunk + first - (ppg // nch * (nch - 1) + 1) * pass_t)


def core(p: dict, wl: dict, mhz: float, memory_beats: float = MEMORY_BEATS) -> dict:
    """Every term of the cycle model at a clock, except the output tail: FactorFlow's levels carry these (target.build).
    memory_beats: the most a port gets from the memory, in millions of beats a second."""
    M, C, P, Q, R, S = layer_dims(wl)
    G, cols, W, ctrl = p["groups"], p["cols"], p["block_W"], knob(p, "grp_ctrl")
    _, ppg, nch, split = groups_of(layer_dims(wl), G, knob(p, "split"))
    n_pos, k = column_positions(p, wl), afeed_k(p, wl)         # of a column: a feeder streams as many for each of them
    n_mb = hw_channels(M, out_cols(p)) // out_cols(p)
    n_pass, blocks = n_mb * ppg, n_pos // W
    # ---- a pass: the slowest of the group, the activation feeder and the drain
    block = W + BLOCK_CYCLES[ctrl] - knob(p, "grp_fuse_write") + LINK_WORD_CYCLES * (link_words(p)[1] - 1) \
        + CHAIN_BLOCK_CYCLES * is_chain(p)
    grp_pass = blocks * block + (0.0 if is_flow(p) else cols + PASS_CYCLES[ctrl])
    rate = AFEED_RATE_FLOW if is_flow(p) else AFEED_RATE_TWO_ROWS if knob(p, "linear") and Q % 2 else afeed_rate(k)
    afeed_pass, drain_pass = rate * n_pos, drain_cycles(p, n_pos, ppg)
    pass_t = max(grp_pass, afeed_pass, drain_pass)
    # ---- the memory
    tm = ROUND_LATENCY_NS * 1e-3 * mhz
    load_rounds = 1 if knob(p, "port_streams") else nch * math.ceil(input_pixels(p, wl) / (p["masters_per_afeed"] * p["line"]))
    memory, beats_a_step = knob(p, "afeed_memory"), load_beats(p, wl) // p["masters_per_afeed"]      # of each port
    round_cycles = tm + (LOADER_ROUND[p["line"]] if memory == "unaligned" else LOADER_SINGLE if p["line"] == 1 else
                         LOADER_START + p["line"] * (LOADER_BEAT + LOADER_STEP / beats_a_step))
    port_cycles = max(1.0, mhz / memory_beats)       # of a beat of a stream: one, unless the memory is slower than the kernel
    late = late_passes(p, wl, pass_t, port_cycles) if knob(p, "one_state_ports") else 0.0
    if knob(p, "port_streams"):
        round_cycles = tm + port_beats(p, wl, nch) * max(port_cycles, 1 + STREAM_LOAD / beats_a_step) * (not knob(p, "one_state_ports"))
    # the weights' beats: a pass has one for each column of the groups, and groups that take them on demand get a pass of zeros at the end
    w_beats, per_beat = (n_pass + zero_pass(p)) * group_modules(p) * p["cols"], weight_beat_cycles(p, tm, port_cycles)
    n_w_own = (w_beats / p["p_w"] + pixels_between(p, wl, nch)) * per_beat
    # the weights that come before the passes: none if they are behind the pixels of the same port. (That the first pass waits for its
    # weights then, for a cycle or two a column of the groups of a feeder beyond the second, is not counted)
    prefetch = min(late, n_w_own) if knob(p, "one_state_ports") else 0.0 if shared_ports(p) else min(w_beats, group_modules(p) * FIFO_DEPTH) / p["p_w"] * per_beat
    n_comp, n_load = n_pass * pass_t, load_rounds * round_cycles + late
    n_w, n_main = main_cycles(n_comp, n_load, n_w_own, prefetch)
    return dict(n_pos=positions(p, wl), n_col=n_pos, n_mb=n_mb, ppg=ppg, n_pass=n_pass, nch=nch, split=split, blocks=blocks, afeed_k=k,
                out_beats=output_words(p, n_pos)[1], grp_pass=grp_pass, afeed_pass=afeed_pass, drain_pass=drain_pass,
                pass_t=pass_t, n_comp=n_comp, tm=tm, port_cycles=port_cycles, load_rounds=load_rounds, round_cycles=round_cycles, late=late, n_load=n_load,
                n_w_own=n_w_own, prefetch=prefetch, n_w=n_w, n_main=n_main, drain_adders=drain_adders(p, n_pos, pass_t),
                # a chain's groups end one after the other: paid once
                chain_skew=(CHAIN_START_CYCLES + (G - 2) * (block + CHAIN_HOP_CYCLES)) if is_chain(p) else 0.0,
                t_write=WRITE_LATENCY_NS * 1e-3 * mhz, t_rt=start_us(p) * mhz)


def start_us(p: dict) -> float:
    """The host's part of each start of the kernel. The addresses of the buffers stay in its registers, unless the layer has strips: each has its own."""
    return HOST_START_US + (knob(p, "strips") > 1) * HOST_ADDRESS_US * bundles_of(p)


def write_cycles(p: dict, beats: int, latency: float) -> float:
    """Cycles an output beat takes a writer that stores `beats` of them: its own loop, or the memory's `latency` when the
    writes it may leave unconfirmed are too few to cover it."""
    return max(WRITE_BEAT + WRITE_ITERATION / writer_step(beats), (latency + WRITE_STATES) / knob(p, "write_outstanding"))


def stream_write_cycles(p: dict, joined: int, port_cycles: float) -> float:
    """The same for a port written as a stream: the merge's loop takes a cycle for each word of a step and one more, or the port
    port_cycles for a beat. joined: the beats of a step. The loop of a merge of one state has no cycle more."""
    return max(port_cycles, (joined / port_word(p) + (not knob(p, "one_state_ports"))) / joined)


def first_weights(p: dict, c: dict) -> float:
    """Cycles that the first pass of a design of one state waits for its weights: those of a pass, if they come behind the pixels of the same port. (That
    each word goes in pieces can make them a few more.) In the others the words that fill the pipelines hide it, or late_passes() counts it."""
    return c["n_w_own"] / c["n_pass"] if knob(p, "one_state") and shared_ports(p) and not knob(p, "one_state_ports") else 0.0


def tail(p: dict, wl: dict, c: dict, fifo: float = FIFO_DEPTH) -> float:
    """Cycles the outputs add to the passes. The columns share p_out memory ports. Where a group's outputs are written while
    its last pass computes them, the array waits when the drains' FIFOs (of so many words) are full, or when a port needs longer for a
    group than the array."""
    joined = output_words(p, c["n_col"])[2]         # the memory words a word of every drain makes
    beats = joined * c["out_beats"]                 # what a port writes of one group of channels
    each = stream_write_cycles(p, joined, c["port_cycles"]) if knob(p, "port_streams") else write_cycles(p, beats * c["n_mb"], c["t_write"])
    group, held = beats * each, joined * min(fifo, c["out_beats"]) * each
    last = c["pass_t"] + (drain_cycles(p, c["n_col"], 1) - c["drain_pass"]) * is_flow(p)      # the pass that writes: its writes are in it alone
    waits = (c["n_mb"] - 1) * max(0.0, group - held - last, group - c["ppg"] * c["pass_t"])
    if is_flow(p):                 # the pairs before the first pass and the words that empty the pipelines; the last group's writes
        streams = knob(p, "port_streams")           # a port of streams writes them while the last pass runs, and waits for its last confirmation
        if knob(p, "one_state"):
            ends = ONE_STATE_CYCLES + first_weights(p, c)
        else:
            ends = 2 * F_.first_pairs(c["n_col"], p["cols"]) + 2 * F_.tail_words(c["n_col"], p["groups"], c["n_pass"], knob(p, "unit_cycles"), knob(p, "fused_sum"), streams)
        n = ends + waits + (max(0.0, group - last) + c["t_write"] + STREAM_ENDS if streams else group)
    elif p["stream_last"]:
        n = waits + max(0.0, group - c["pass_t"])
    else:
        n = c["n_mb"] * group
    return n + c["chain_skew"]


def predict(p: dict, wl: dict, mhz: float) -> dict:
    """The whole prediction at a clock: core() and the output tail. FactorFlow's latency for the point is n_main."""
    c = core(p, wl, mhz)
    n_tail = tail(p, wl, c)
    fixed = n_tail + c["t_rt"]
    return dict(c, n_tail=n_tail, fixed_cycles=fixed, cycles=c["n_main"] + fixed, time_ms=(c["n_main"] + fixed) / (mhz * 1e3))


def simulated_cycles(p: dict, wl: dict, latency: int) -> float:
    """The prediction for the simulation, whose memory answers after `latency` cycles, however fast its beats are asked for, and
    without the host's part."""
    c = dict(core(p, wl, latency / (ROUND_LATENCY_NS * 1e-3), math.inf), t_write=latency)
    return c["n_main"] + tail(p, wl, c)


# ============================================================================ resources
# (LUT, DSP) of an fp32 unit without registers: the Xilinx cores ("vendor") or Bambu's own
OPERATORS = {"vendor": {"mul": (87, 2), "add": (237, 2)}, "bambu": {"mul": (108, 2), "add": (361, 0)}}
LUT_ADDER_LUT = 120            # a Xilinx adder built without its 2 DSP: LUTs more
# ---- the compute group: LUTs of a column with its Xilinx units, W = 16, and what each parameter changes
# a Xilinx unit of more cycles against one of one cycle, (LUTs of the synthesised core, flip-flops)
SLOW_UNIT = {3: {"add": (-9, 136), "add without DSP": (-5, 75), "mul": (-8, 48)},
             5: {"add": (-17, 143), "add without DSP": (-10, 188), "mul": (-10, 154)}}
GRP_LUT = 750                  # of the group besides its columns
GRP_COL_LUT, GRP_COL_LUT_PER_W = 7_142.93, 47.445
GRP_ND_LUT, GRP_COALESCE_LUT, GRP_NARROW_LUT = -160.0, -195.0, 14.25
GRP_FUSE_LUT_PER_W = 16.0
GRP_ZERO_RESET_LUT, GRP_ZERO_RESET_LUT_PER_W = -438.4, -29.357
CHAIN_COL_LUT, CHAIN_COL_LUT_PER_W = 990.25, 52.625     # a column of a chained group, besides one adder more
FLOW_GRP_LUT = 305.0           # the flow group, its units apart: every register keeps, resets or takes its value by its own pins
FLOW_PAIRS = 25                                 # the position pairs of a pass for which the flow's sizes below are
PACER_LUT, PACER_FF = 722, 1_228                # ... and the weight pacer in front of it, the same for any pass
ASK_LUT, ASK_FF = 24, 5                         # ... or, without one, what the group's reads take that ask for a word or for none
# ... whose columns add their products in one operation: the group, a column, each of its products made without a DSP of the shared kind,
# and each position pair of a word beyond the first. The placer finds nothing more to pair in them (PAIRED_LUT)
FUSED_LUT, FUSED_COL_LUT, FUSED_LANE_LUT, FUSED_PAIR_LUT = 1_598.0, 1_818.0, 96.2, 979.0
# ... and take a position a cycle in a loop of one state, with the registers beside them that keep their weights
ONE_LUT, ONE_COL_LUT, ONE_FF, ONE_COL_FF = 1_252.0, 1_851.5, 971.0, 2_135.5
# ---- the drains, their adders apart; inputs x positions a beat
DRAIN_STREAM_LUT = (97.0, 116.42)               # shipped, writing during the last pass: base, per input x position
DRAIN_DUMP_LUT = (2_282.4, -332.74, 76.957)     # shipped, writing after it: base, per input, per input x position
DRAIN_MIN_LUT = 2_033
DRAIN1_LUT = {16: 2_258, 2: 894}                # shipped, one input: by the positions of an accumulator word
DRAIN_LEAN_LUT = (359.70, 374.05, 8.8447)       # lean: base, per input, per input x position
DRAIN_FLOW_LUT, DRAIN_FLOW_LUT_PER_INPUT = 251.0, 3.25
DRAIN_FUSED_LUT, DRAIN_FUSED_LUT_PER_INPUT = 571.0, 143.3       # that of a fused sum adds in one operation: it has no adders apart
DRAIN_ONE_LUT, DRAIN_ONE_FF = (484.0, 116.0), (439.0, 156.4)     # ... in a loop of one state: base, per input
DRAIN_COUNTERS_LUT, DRAIN_COUNTERS_FF = 84, 63  # ... whose counters have the bits they need (one_state_ports): so many less
FLOW_ACC_BITS, SRL_DEPTH, FLOW_ACC_LUT = 64, 32, 64     # the flow drain's accumulator: LUTs used as shift registers; those in DRAIN_FLOW_LUT
HELD_WORDS, HELD_LUT, HELD_FF = 512, 0.0, 13.0          # ... in block RAM, a FIFO of the drain to itself: its words in a block; the FIFO, less what the drain saves
ACC_BRAM = {1: 2, 2: 2, 4: 8, 8: 16, 16: 32}    # block RAM of an accumulator, by the positions of its word
# ---- the feeders
AFEED_LUT, AFEED_PORT_LUT = 4_629, 798          # the feeder, and each of its memory ports
AFEED_LINE_LUT = {1: 0, 2: 786, 4: 1_052}       # each port's cache, by the beats of a request
AFEED_FLOW_LUT, AFEED_FLOW_FF = -1_297, -3_206  # the flow's feeder against the other
LINE_BRAM = 8                                   # block RAM of a cache of 4 lines: each beat of its line
# ... the flow's feeder whose memories are not "unaligned": its loader keeps one request, in registers
FEEDER_LUT, FEEDER_PORT_LUT, FEEDER_LINE_LUT = 1_619, 122, {1: 0, 2: 278, 4: 537, 8: 1_208, 16: 2_378, 32: 5_296}
FEEDER_FF, FEEDER_PORT_FF, FEEDER_LINE_FF = 2_501, 542, 1_028            # the last for each beat of a request
TURN_LUT = {1: 0, 2: .5, 3: .75, 4: 1, 5: 1.5, 6: 1.5, 7: 1.5, 8: 1.5}       # of a bit, to choose one of so many places
PARITY_LUT, PARITY_FF = 2_000, 2_300            # two banks: the two pixels of each pair change places
FEEDER_OUTPUT_LUT, FEEDER_OUTPUT_FF = 10, 5       # each output after the first: its control wires, the data is one register
PARITY_FANOUT_LUT = 1_010      # more than two outputs: Vivado doubles the LUTs that change places, one a data bit
# ... and with words of N > 1 pairs: bit by bit, from how it is made. The two words of an iteration share the FIFO's port. Without banks a
# word's register is the block RAM's own; with them the loader holds a beat for every bank but the last, and a word is rotated
# before its register: a LUT chooses one of 4 bits, or half a LUT one of 2
WORD_BITS, HELD_PAIRS_FF = 1_024, 2_048
# ... whose ports are streams, and each beat is stored when it comes: with words of one pair; of more, and each pair of them
STREAM_FEEDER_LUT, STREAM_FEEDER_FF = (1_669, 83, 641), (2_945, 655, 77.5)
STREAM_FEEDER_PORT_LUT, STREAM_FEEDER_PORT_FF, STREAM_PARITY_LUT, STREAM_PARITY_FF = 18, 520, 1_023, 2_037      # each port more; two banks
BANK_WORDS, BANK_BRAM, MIN_BANK_BRAM = 512, 8, 32       # a 512-bit memory: block RAM for each 512 words, and at least
WFEED_LUT = {1: (86.4, 507.1), 4: (112.2, 557.0)}       # requests of one beat, longer: (feeder, each group it feeds)
WFEED_LINE_LUT = 126.0                                  # a beat of the request, kept in a cache of 4 lines
WFEED_REG_LUT, WFEED_REG_LUT_PER_BEAT = -109.6, 140.4   # the feeder, and a beat of the request kept in registers
REQUEST_BITS, REQUESTS_LUT, REQUESTS_FF = 40, 97, 106   # a request, and the module that writes those of a port read as a stream
WFEED_STREAM_LUT, WFEED_STREAM_FF = (60.0, 255.0, 5.9), (1_062.0, 0.0, 5.0)      # its feeder: base, each group it feeds, each beat of a pass
# ---- the rest
FIFO_LUT, FIFO_LUT_PER_BIT = 20, 296 / 512
MERGE_LUT, WRITER_LUT = 243.125, 890            # a memory word of a step of the merge: it has one for every drains_per_word drains; the writer
# ... of a memory port of streams. A drain that writes a word in every iteration, against one that stops to write: a word of 64 bits, and
# each bit more. The merge: base, a bit it reads in a step; a bit of the word it writes, at least and for each word of a step. The writer
DRAIN_VALID_LUT, DRAIN_VALID_FF = (28.0, 0.41), (-52.0, -0.74)
STREAM_MERGE_LUT, STREAM_MERGE_WORD_LUT, STREAM_MERGE_FF = (63.0, 0.515), (1.05, 0.55), (85, 2)
STREAM_WRITER_LUT, STREAM_WRITER_FF = 268, 180
# ... of one state (one_state_ports): an activation feeder with the memory of its pixels; what deals the beats of a port out; the merge, and each
# bit of a memory word for each beat of a step, if there are several
ONE_FEEDER_LUT, ONE_FEEDER_FF, ONE_DEAL_LUT, ONE_DEAL_FF, ONE_MERGE_LUT, ONE_MERGE_FF = 130, 620, 55, 35, (20, 0.33), 20
TOP_LUT, TOP_LUT_PER_PORT = 740, 100            # the kernel's top level
PLATFORM_LUT, PLATFORM_LUT_PER_PORT = 144_267, 4_525           # outside the kernel: the shell and the memory ports
PAIRED_LUT = 0.128             # every size here is counted after synthesis; the placer then puts this share of them in LUTs that hold two functions
# ---- flip-flops: base, per column, per column and position of a block beyond 8
GRP_FF = {"plain": (3_780.0, 4_098.5, 80.0), "coalesced": (3_196.0, 3_148.0, 80.0), "fused": (3_197.0, 3_020.0, 64.0)}
FLOW_GRP_FF, FLOW_COL_FF, CHAIN_GRP_FF = 2_707.7, 2_627.2, 1.5087       # the last one times the group's
# ... of them: a channel's weights, of this pass, of the next, and of the lanes' second position; and the pairs of a word beyond the first,
# in the word read ahead and at the lanes
FLOW_CHANNEL_FF, FLOW_PAIR_FF = 1_536, 2_048
FUSED_FF, FUSED_COL_FF, FUSED_LANE_FF, FUSED_CHANNEL_FF, FUSED_PAIR_FF = 2_913.0, 2_099.0, 29.2, 949, 2_156
DRAIN_FF, DRAIN_FF_PER_INPUT_POSITION, DRAIN_MIN_FF = -3_117.0, 221.7, 2_962.0
DRAIN_LEAN_FF = (1_273.0, 165.0, 61.5)          # base, per input, per input x position
DRAIN_FLOW_FF, DRAIN_FLOW_FF_PER_INPUT, DRAIN_FLOW_FF_PER_PAIR = 1_420.0, 182.25, 1.0    # the last one: each pair beyond FLOW_PAIRS
DRAIN_FUSED_FF, DRAIN_FUSED_FF_PER_INPUT = 2_155.0, 280.0
AFEED_FF, AFEED_PORT_FF, WFEED_FF, WFEED_REG_FF, WFEED_REG_FF_PER_BEAT = 7_650, 600, 2_055, 1_380, 1_025
MERGE_FF, WRITER_FF, FIFO_FF, TOP_FF = 11, 3_015, 15, 600        # the merge's for a drain, besides the registers of its words
PIECES_LUT, MEMORY_BITS = (6.0, 0.5, 1.5), 14      # a link whose words go in pieces, each bit of a word, and each piece; so many bits of a FIFO's memory take 8 LUTs
HALVES_LUT, HALVES_FF = 4, 5   # what sends a feeder's words in halves to all its groups, besides one of each for a bit
LINK_REGISTER_LUT = 10              # a FIFO's early "full"
PLATFORM_FF, PLATFORM_FF_PER_PORT = 159_802, 4_900


def bank_bram(words: int) -> int:
    """Block RAM of an on-chip memory of `words` 512-bit words."""
    return max(MIN_BANK_BRAM, BANK_BRAM * ((1 << max(0, (words - 1).bit_length())) // BANK_WORDS))


def word_bram(words: int) -> float:
    """Block RAM of a memory of `words` 512-bit words that are always read and written whole: 36 bits a block for 1,024 words,
    18 for twice as many."""
    return math.ceil(28.4 * max(1, 1 << max(0, (words - 1).bit_length() - 10))) / 2


def stored_bram(words: int) -> float:
    """Block RAM of the memory of an activation feeder of one state: as word_bram(), and a block has 72 bits of 512 words."""
    return 7.5 if words <= 512 else word_bram(words)


def fifo_lut(bits: int) -> float:
    return FIFO_LUT + FIFO_LUT_PER_BIT * bits


def pieces_lut(bits: int, k: int, cut: bool = False) -> float:
    """The LUTs that send a link's words of so many bits in k pieces, unless their writer has them cut, and those of the FIFO that has a memory for
    each piece."""
    sender, each, piece = PIECES_LUT
    return ((sender + each * bits) * (not cut) + piece * k + 8 * (k * math.ceil(bits / k / MEMORY_BITS) - math.ceil(bits / MEMORY_BITS))) * (k > 1)


def pieces_ff(bits: int, k: int, cut: bool = False) -> float:
    """Its registers: at the writer's end all pieces of a word but one, and which have gone; at the other end which come next."""
    return (k + (k + 2 + bits * (k - 1) / k) * (not cut)) * (k > 1)


def link_registers(readers: int = 1) -> float:
    """The registers on the way of a link's bit, on average over the regions its ends can sit in: one in every region it passes, its ends'
    included, and none if they sit in the same. Where several readers share them: one in every region that a link to one of them passes."""
    at_all, beyond = 1 - N_SLR ** -readers, 1 - (1 - 1 / N_SLR) ** readers          # a reader sits elsewhere; one sits in a certain region
    return at_all * 5 / 3 + beyond * 4 / 3                                             # of three regions in a row, the writer in any


def _column_lut(p: dict) -> float:
    """LUTs of one column of a compute group, its floating-point units included."""
    W, ops, ven = p["block_W"], OPERATORS[p["pe"]], OPERATORS["vendor"]
    units = MULS_PER_COL * ops["mul"][0] + ADDS_PER_COL * ops["add"][0]
    extra = knob(p, "grp_lut_adders") * LUT_ADDER_LUT
    if is_flow(p):
        return units + extra
    lut = GRP_COL_LUT + GRP_COL_LUT_PER_W * (W - 16) + units - MULS_PER_COL * ven["mul"][0] - ADDS_PER_COL * ven["add"][0] + extra
    if knob(p, "grp_ctrl") == "nd":
        lut += GRP_ND_LUT
    if knob(p, "grp_coalesce"):
        lut += GRP_COALESCE_LUT
    if knob(p, "grp_fuse_write"):
        lut += GRP_FUSE_LUT_PER_W * W
    if knob(p, "grp_zero_reset"):
        lut += GRP_ZERO_RESET_LUT + GRP_ZERO_RESET_LUT_PER_W * W
    if link_words(p)[1] > 1:
        lut += GRP_NARROW_LUT
    return lut


def _drain_lut(p: dict, n_pos: int) -> float:
    """LUTs of a drain, its adders apart."""
    n, wd, body = drain_inputs(p), drain_beat(p), knob(p, "drain_body")
    if knob(p, "one_state"):
        return (DRAIN_ONE_LUT[0] + DRAIN_ONE_LUT[1] * n - DRAIN_COUNTERS_LUT * knob(p, "one_state_ports")) / (1 - PAIRED_LUT)
    if body == "flow":             # the sums of a pass wait in shift registers, but for the pairs that are being added, or in block RAM
        fused = knob(p, "fused_sum")
        waiting = HELD_LUT if knob(p, "drain_blocks") else FLOW_ACC_BITS * -(-(n_pos // 2 - (F_.FUSED_DRAIN if fused else 1)) // SRL_DEPTH)
        base, each = (DRAIN_FUSED_LUT, DRAIN_FUSED_LUT_PER_INPUT) if fused else (DRAIN_FLOW_LUT - FLOW_ACC_LUT, DRAIN_FLOW_LUT_PER_INPUT)
        return base + each * n + waiting
    if body == "lean":
        a, i, x = DRAIN_LEAN_LUT
        return a + i * n + x * n * wd
    if is_chain(p):
        return DRAIN1_LUT[2 if drain_acc_word(p) <= 2 else 16]
    if p["stream_last"]:
        return DRAIN_STREAM_LUT[0] + DRAIN_STREAM_LUT[1] * n * wd
    a, i, x = DRAIN_DUMP_LUT
    return max(DRAIN_MIN_LUT, a + i * n + x * n * wd)


def _drain_bram(p: dict, n_pos: int) -> float:
    """Block RAM of a drain's accumulator."""
    if knob(p, "one_state"):                    # 32 bits a word: half a block for 512 of them
        return max(0.5, F_.one_state_depth(n_pos) / (2 * HELD_WORDS))
    if not is_flow(p):
        return ACC_BRAM[drain_acc_word(p)]
    return max(1, F_.held_depth(n_pos, knob(p, "fused_sum")) // HELD_WORDS) if knob(p, "drain_blocks") else 0


def _drain_ff(p: dict, n_pos: int) -> float:
    n, wd, body = drain_inputs(p), drain_beat(p), knob(p, "drain_body")
    if knob(p, "one_state"):
        return DRAIN_ONE_FF[0] + DRAIN_ONE_FF[1] * n + HELD_FF - DRAIN_COUNTERS_FF * knob(p, "one_state_ports")
    if body == "flow":
        # it holds its output word twice, to fill it and to send it; that of a fused sum once more, half chosen
        base, each, copies = (DRAIN_FUSED_FF, DRAIN_FUSED_FF_PER_INPUT, 3) if knob(p, "fused_sum") else (DRAIN_FLOW_FF, DRAIN_FLOW_FF_PER_INPUT, 2)
        waiting = HELD_FF if knob(p, "drain_blocks") else DRAIN_FLOW_FF_PER_PAIR * (n_pos // 2 - FLOW_PAIRS)
        return base - copies * (512 - output_words(p, n_pos)[0]) + each * n + waiting
    if body == "lean":
        a, i, x = DRAIN_LEAN_FF
        return a + i * n + x * n * wd
    return max(DRAIN_MIN_FF, DRAIN_FF + DRAIN_FF_PER_INPUT_POSITION * n * wd)


def _afeed(p: dict, words: int, turned: int) -> tuple:
    """An activation feeder that holds `words` pixels. The flow's reads two of them at a time. turned: hardware.turns()."""
    ports, line, flow, memory = p["masters_per_afeed"], p["line"], is_flow(p), knob(p, "afeed_memory")
    more = knob(p, "m_groups") - 1
    if knob(p, "one_state_ports"):
        return ONE_FEEDER_LUT, 0, stored_bram(words), ONE_FEEDER_FF
    if memory == "unaligned":
        return (AFEED_LUT + FEEDER_OUTPUT_LUT * more + ports * (AFEED_PORT_LUT + AFEED_LINE_LUT[line]) + (AFEED_FLOW_LUT if flow else 0), 0,
                (AFEED_PACK * knob(p, "col_positions") if flow else 1) * bank_bram(words) + (ports * LINE_BRAM * line if line > 1 else 0),
                AFEED_FF + FEEDER_OUTPUT_FF * more + ports * AFEED_PORT_FF + (AFEED_FLOW_FF if flow else 0))
    parity, N = memory == "parity", knob(p, "col_positions")
    n = AFEED_PACK * N                              # the memories that give the pixels of a word
    if knob(p, "port_streams"):
        (one, base, pair), (one_ff, base_ff, pair_ff) = STREAM_FEEDER_LUT, STREAM_FEEDER_FF
        if N == 1:
            lut, ff = one + (STREAM_PARITY_LUT + PARITY_FANOUT_LUT * (more > 1)) * parity, one_ff + STREAM_PARITY_FF * parity
        else:
            lut = base + pair * N + 2 * WORD_BITS * N * (1 if turned == 3 else TURN_LUT[turned]) * parity
            ff = base_ff + pair_ff * N + 2 * WORD_BITS * N * parity
        return (lut + FEEDER_OUTPUT_LUT * more + STREAM_FEEDER_PORT_LUT * (ports - 1), 0, n * word_bram(-(-words // n) if parity else words),
                ff + FEEDER_OUTPUT_FF * more + STREAM_FEEDER_PORT_FF * (ports - 1))
    lut, ff = (PARITY_LUT + PARITY_FANOUT_LUT * (more > 1)) * parity, PARITY_FF * parity
    if N > 1:
        lut = WORD_BITS * (N - 1) + 2 * WORD_BITS * N * TURN_LUT[turned] * parity
        ff = -HELD_PAIRS_FF + (2 * WORD_BITS * N + WORD_BITS // 2 * (n - 1)) * parity
    return (FEEDER_LUT + FEEDER_OUTPUT_LUT * more + ports * (FEEDER_PORT_LUT + FEEDER_LINE_LUT[line]) + lut, 0,
            n * word_bram(-(-words // n) if parity else words),
            FEEDER_FF + FEEDER_OUTPUT_FF * more + ports * (FEEDER_PORT_FF + (FEEDER_LINE_FF * line if line > 1 else 0)) + ff)


def module_sizes(p: dict, wl: dict) -> dict:
    """{kind: (LUT, DSP, block RAM, flip-flops) of ONE module}, FIFOs apart. "grpc": a group chained to the one before it.
    A flow group includes its weight pacer and the FIFO between the two, or what lets it ask for its weights."""
    c = core(p, wl, 100)
    G, cols, W, flow = p["groups"], columns(p), p["block_W"], is_flow(p)
    ops, wline = OPERATORS[p["pe"]], p["wline"]
    col = _column_lut(p)
    dsp = MULS_PER_COL * ops["mul"][1] + (ADDS_PER_COL - knob(p, "grp_lut_adders")) * ops["add"][1]
    fused, lanes = flow and knob(p, "fused_sum"), knob(p, "fused_lut_lanes")
    weights = (ASK_LUT, ASK_FF) if knob(p, "weights_on_demand") else (PACER_LUT + fifo_lut(512), PACER_FF)
    if knob(p, "one_state"):
        grp = ((ONE_LUT + cols * (ONE_COL_LUT + FUSED_LANE_LUT * lanes)) / (1 - PAIRED_LUT), group_dsps(p), 0, ONE_FF + cols * (ONE_COL_FF + FUSED_LANE_FF * lanes))
    elif fused:
        shared, pairs = cols - p["cols"], knob(p, "col_positions") - 1
        grp = (weights[0] + (FUSED_LUT + cols * (FUSED_COL_LUT + FUSED_LANE_LUT * lanes) + FUSED_PAIR_LUT * pairs) / (1 - PAIRED_LUT),
               group_dsps(p), 0,
               FUSED_FF + (FUSED_COL_FF + FUSED_LANE_FF * lanes) * cols + weights[1] - FUSED_CHANNEL_FF * shared + FUSED_PAIR_FF * pairs)
    elif flow:
        shared, pairs = cols - p["cols"], knob(p, "col_positions") - 1          # columns without weights of their own, words of more pairs
        grp = (FLOW_GRP_LUT + weights[0] + cols * col, cols * dsp, 0,
               FLOW_GRP_FF + FLOW_COL_FF * cols + weights[1] - FLOW_CHANNEL_FF * shared + FLOW_PAIR_FF * pairs)
    else:
        a, b, w = GRP_FF["fused" if knob(p, "grp_fuse_write") else "coalesced" if knob(p, "grp_coalesce") else "plain"]
        grp = (GRP_LUT + cols * col, cols * dsp, 0, a + cols * (b + w * (W - 8)))
    late = [0, 0]               # what the drain's adders with registers inside add (flow.slow_levels())
    if knob(p, "unit_cycles") > 1:
        without = knob(p, "grp_lut_adders")
        slow, units = SLOW_UNIT[knob(p, "unit_cycles")], {"mul": MULS_PER_COL, "add": ADDS_PER_COL - without, "add without DSP": without}
        more = [sum(n * slow[u][r] for u, n in units.items()) for r in (0, 1)]
        grp = (grp[0] + cols * more[0], *grp[1:3], grp[3] + cols * more[1])
        # of both positions: every adder of the first level, and the last one
        n = drain_inputs(p)
        late = [x * (n * (n > 1) + 2 * (F_.slow_levels(n) == 2)) for x in slow["add"]]
    joined, share = drains_of(p) // knob(p, "p_out"), knob(p, "drains_per_word")
    outputs = group_modules(p) // p["p_w"]
    per_feeder, per_output = WFEED_LUT[1 if wline == 1 else 4]
    registers = wline > 1 and knob(p, "wline_count") == 1
    if registers:
        per_feeder = WFEED_REG_LUT + WFEED_REG_LUT_PER_BEAT * wline
    elif wline > 1:
        per_feeder += WFEED_LINE_LUT * wline
    out = {"grp": grp,
           "drain": (_drain_lut(p, c["n_col"]) + c["drain_adders"] * ops["add"][0] + late[0], c["drain_adders"] * ops["add"][1],
                     _drain_bram(p, c["n_col"]), _drain_ff(p, c["n_col"]) + late[1]),
           "afeed": _afeed(p, c["nch"] * stored_pixels(p, wl), turns(p, wl)),
           "wfeed": (per_feeder + per_output * outputs, 0, LINE_BRAM * wline if wline > 1 and not registers else 0,
                     WFEED_REG_FF + WFEED_REG_FF_PER_BEAT * wline if registers else WFEED_FF),
           # it registers every word it reads, and the memory word it makes of several
           "merge": (MERGE_LUT * joined / share, 0, 0, joined * (MERGE_FF + 512 / share * (1 + (share > 1)))), "writer": (WRITER_LUT, 0, 0, WRITER_FF)}
    if knob(p, "port_loaders") and not knob(p, "port_streams"):         # a port of the feeder's, in a module of its own
        lut, dsp, bram, ff = out["afeed"]
        ports, line = p["masters_per_afeed"], p["line"]
        port = (FEEDER_PORT_LUT + FEEDER_LINE_LUT[line], FEEDER_PORT_FF + (FEEDER_LINE_FF * line if line > 1 else 0))
        out["afeed"] = (lut - ports * port[0], dsp, bram, ff - ports * port[1])
        out["aload"] = (*port[:1], 0, 0, port[1])
    if halved(p):                       # what sends its words in halves sits beside a feeder
        lut, dsp, bram, ff = out["afeed"]
        word = AFEED_PACK * knob(p, "col_positions") * 512
        out["afeed"] = (lut + word + HALVES_LUT, dsp, bram, ff + word + HALVES_FF)
    if knob(p, "port_streams"):         # a port's requests, their FIFO, and where several groups share the weights' port, its FIFO and feeder
        part, word, words = 512 // share, merge_word(p), -(-joined // share) // port_word(p)       # bits of a drain's word and of the merge's
        if not knob(p, "one_state"):
            lut, dsp, bram, ff = out["drain"]
            out["drain"] = (lut + DRAIN_VALID_LUT[0] + DRAIN_VALID_LUT[1] * (part - 64), dsp, bram, ff + DRAIN_VALID_FF[0] + DRAIN_VALID_FF[1] * (part - 64))
        least, each = STREAM_MERGE_WORD_LUT
        out["merge"] = (STREAM_MERGE_LUT[0] + STREAM_MERGE_LUT[1] * joined * part + word * max(least, each * words), 0, 0,
                        STREAM_MERGE_FF[0] + STREAM_MERGE_FF[1] * joined * part)
        # with the FIFOs of the requests and of their confirmations, and the choice between the two beats of a word
        out["writer"] = (STREAM_WRITER_LUT + fifo_lut(REQUEST_BITS) + fifo_lut(1) + word // 2 * (port_word(p) > 1), 0, 0, STREAM_WRITER_FF + 2 * FIFO_FF)
        ask = REQUESTS_LUT + fifo_lut(REQUEST_BITS), REQUESTS_FF + FIFO_FF
        outputs, a_pass = outputs + shared_ports(p) / p["p_w"], outputs * p["cols"]           # the pixels of a shared port are one output more
        deal = weight_feeders(p) * (WFEED_STREAM_LUT[0] + WFEED_STREAM_LUT[1] * outputs + WFEED_STREAM_LUT[2] * a_pass + fifo_lut(512)), \
            weight_feeders(p) * (WFEED_STREAM_FF[0] + WFEED_STREAM_FF[1] * outputs + WFEED_STREAM_FF[2] * a_pass + FIFO_FF)
        if knob(p, "one_state_ports"):
            out["merge"] = (ONE_MERGE_LUT[0] + ONE_MERGE_LUT[1] * 512 * words * (words > 1), 0, 0, ONE_MERGE_FF)
            deal = weight_feeders(p) * (ONE_DEAL_LUT + fifo_lut(512)), weight_feeders(p) * (ONE_DEAL_FF + FIFO_FF)
        out["aload"], out["wfeed"] = (ask[0], 0, 0, ask[1]), (ask[0] + deal[0], 0, 0, ask[1] + deal[1])
    if is_chain(p):
        out["grpc"] = (grp[0] + cols * (CHAIN_COL_LUT + CHAIN_COL_LUT_PER_W * W + ops["add"][0]), grp[1] + cols * ops["add"][1],
                       0, grp[3] * CHAIN_GRP_FF)
    return out


def platform_lut(bundles):
    """The LUTs outside the kernel, before the placer. Works on arrays."""
    return PLATFORM_LUT + PLATFORM_LUT_PER_PORT * bundles


# What a MAC takes of the chip's core supply, with its part of all that brings its operands and takes its result away: with a core for every operation,
# with units that add all products in one operation, and with those in a loop of one state
MAC_PJ = {"fp32": {"cores": 102, "fused": 65, "one state": 51}}


def kernel_milliamps(p: dict, mhz: float) -> float:
    """What the kernel draws of the core supply: every PE does a MAC in every cycle."""
    unit = "one state" if knob(p, "one_state") else "fused" if knob(p, "fused_sum") else "cores"
    return MAC_PJ[p["precision"]][unit] * LANES * group_modules(p) * columns(p) * mhz / (CORE_VOLTS * 1e3)


def milliamps(p: dict, wl: dict) -> float:
    """What the whole chip draws of its core supply, at the clock asked for."""
    return core_milliamps(kernel_milliamps(p, asked_mhz(p, wl)))


def whole_device(p: dict, wl: dict, bd=None, size: dict = None) -> dict:
    """{lut, dsp, bram, ff, bundles, milliamps} of the whole device, shell included, not rounded. size: module_sizes(), if known."""
    bd = bd or BOARDS[DEFAULT_BOARD]
    size, G, cols, bundles = size or module_sizes(p, wl), group_modules(p), drains_of(p), bundles_of(p)
    count = {"grp": 1 if is_chain(p) else G, "grpc": G - 1, "drain": cols, "afeed": p["groups"], "wfeed": p["p_w"],
             "merge": knob(p, "p_out"), "writer": knob(p, "p_out"), "aload": p["groups"] * p["masters_per_afeed"] - shared_ports(p)}
    lut, dsp, bram, ff = (sum(count[k] * s[r] for k, s in size.items()) for r in range(4))
    links, cut = G * columns(p), pieces(p, wl)
    if knob(p, "port_loaders"):
        lut += p["groups"] * p["masters_per_afeed"] * fifo_lut(512)
    if knob(p, "link_registers"):       # on the links whose ends can sit apart: the floorplan, which says which do, comes after the sizes
        # how many words go apart, their bits, and how many readers get each over the same registers
        apart = ((links, link_words(p)[0] // cut["sums"], 1), (G, 512 // cut["weights"], 1),
                 (G if cut["pixels"] == 1 else p["groups"], 1024 * knob(p, "col_positions") // cut["pixels"], 1 if cut["pixels"] == 1 else knob(p, "m_groups")),
                 (p["groups"] * p["masters_per_afeed"] * knob(p, "port_loaders"), 512, 1), (knob(p, "p_out"), merge_word(p) // cut["beats"], 1))
        lut += LINK_REGISTER_LUT * sum(n * readers for n, _, readers in apart)
        ff += sum(link_registers(readers) * n * (bits + 2) for n, bits, readers in apart)
    one = knob(p, "one_state")          # its drains have their words cut, and its groups' FIFOs hold halves
    for n, bits, k, has in ((links, link_words(p)[0], cut["sums"], False), (G, 512, cut["weights"], False),
                            (cols, 512 // knob(p, "drains_per_word"), cut["outputs"], one), (knob(p, "p_out"), merge_word(p), cut["beats"], False)):
        lut, ff = lut + n * pieces_lut(bits, k, has), ff + n * pieces_ff(bits, k, has)
    lut += G * fifo_lut(1024 * knob(p, "col_positions") // (1 + one)) + G * fifo_lut(512) + knob(p, "p_out") * fifo_lut(merge_word(p)) \
        + cols * fifo_lut(512 // knob(p, "drains_per_word")) + links * fifo_lut(link_words(p)[0])
    return {"lut": (1 - PAIRED_LUT) * (lut + platform_lut(bundles) + TOP_LUT + TOP_LUT_PER_PORT * bundles), "dsp": dsp + bd.shell["dsp"],
            "bram": bram + bd.shell["bram"], "bundles": bundles, "milliamps": milliamps(p, wl),
            "ff": ff + FIFO_FF * (2 * G + cols + knob(p, "p_out") + links) + TOP_FF + PLATFORM_FF + PLATFORM_FF_PER_PORT * bundles}


def resources(p: dict, wl: dict, bd=None) -> dict:
    """{lut, dsp, bram, ff, bundles, milliamps} of the whole device, shell included. The clock changes only the current: the tools
    copy logic only for a clock the kernel can't reach, and FactorFlow never asks for one."""
    return {k: round(round(v, 6)) for k, v in whole_device(p, wl, bd).items()}      # a half stays one, however it was added up


# ============================================================================ the clock
# The path that limits every kernel is an addition: a register, multiplexers, a latency-0 adder, a register, in one cycle.
# Slower units (unit_cycles) have registers inside, and the longest stage of an adder takes its place; the drain's
# accumulation keeps the latency-0 adder, which has two cycles there. Then the long wires matter: a memory port without
# registers, between its module and the memory controller, and, where the links have no registers, the "full" that comes back
# from a FIFO in another region, the start and the reset.
ADDER_LOOP_NS = {"vendor": 7.52, "bambu": 9.77}      # with no multiplexer but the adder's own, in a module alone on the chip
ADDER_STAGE_NS = {3: 3.95, 5: 3.04}                  # the longest stage of a Xilinx adder of so many cycles, in a group alone
# In a kernel whose groups add their products in one operation every path is short on logic and the wires decide: the activations and
# the control go to every column of a group, and the slowest path grows with its side, the root of its columns: SIDE_NS each.
# WHOLE_KERNEL_NS apart, beside the vendor's shell. In a group of one state no register waits for a condition, and nothing chooses what a unit takes
FUSED_NS, ONE_NS, SIDE_NS = 2.63, 2.46, 0.135
CONTROL_NS = 3.74              # a group's state to the thousands of registers it steps, WHOLE_KERNEL_NS apart: nearly all wire. Alone 3.14
HELD_ADDER_NS = 6.91                                 # the accumulation of a flow drain alone: two cycles
PORT_NS = 5.25                 # a memory port without registers, WHOLE_KERNEL_NS apart: it is only in a whole kernel
LINK_NS = 5.6                  # a FIFO's "full" from another region into its writer's control, the start or the reset: the same
MUX_NS = {"group": 0.85, "drain": 0.38}      # one level of multiplexer more: a LUT and its select's net, longer in a group (~50,000 LUTs)
WHOLE_KERNEL_NS = 0.52         # the slowest module of a whole kernel, against one alone


def mux_levels(p: dict) -> dict:
    """The levels of multiplexer in the adder loop of a group and of a drain, besides the adder's own: a group whose control is
    shared by its steps selects the operand and the register written, unless the registers are merged; the flow has neither.
    The shipped drain selects among all the words that reach it, 4 to a LUT; the lean one doesn't depend on their number."""
    ctrl, body = knob(p, "grp_ctrl"), knob(p, "drain_body")
    merged = ctrl == "nd" and knob(p, "grp_coalesce") and knob(p, "grp_zero_reset")
    words = p["groups"] * link_words(p)[0] / 32
    return {"group": 0 if ctrl == "flow" else 1 if merged else 2,
            "drain": {"flow": 0, "lean": 2}.get(body, math.ceil(math.log(words, 4) - 1e-9))}


def longest_paths(p: dict) -> list:
    """[(ns in a module alone on the chip, the cycles it has)] of the paths that can limit the clock."""
    n = knob(p, "unit_cycles")
    ports = [] if knob(p, "port_loaders") else [(PORT_NS, 1)]
    ports += [] if knob(p, "link_registers") else [(LINK_NS, 1)]
    if knob(p, "fused_sum"):
        return [((ONE_NS if knob(p, "one_state") else FUSED_NS) + SIDE_NS * columns(p) ** 0.5, 1), *ports]
    if n > 1:
        return [(ADDER_STAGE_NS[n], 1), (CONTROL_NS, 1), (HELD_ADDER_NS, 2), *ports]
    return [(ADDER_LOOP_NS[p["pe"]] + max(MUX_NS[m] * k for m, k in mux_levels(p).items()), 1), *ports]


def clock_of(p: dict, wl: dict, fp: dict = None) -> float:
    """MHz the design is predicted to reach. It doesn't depend on the floorplan fp."""
    return min(1000 * cycles / (ns + WHOLE_KERNEL_NS) for ns, cycles in longest_paths(p))


def asked_mhz(p: dict, wl: dict, fp: dict = None) -> int:
    """The clock to ask for: the card's step at or below the predicted one, or so many steps slower. A kernel that reaches less runs at what it
    reaches, so a wrong law costs the difference and no margin is needed; one asked for far more than it can reach comes out slower than it could be."""
    return min(CLOCK_MAX, CLOCK_STEP * math.floor(clock_of(p, wl, fp) / CLOCK_STEP + 1e-9)) - CLOCK_STEP * knob(p, "slower")
