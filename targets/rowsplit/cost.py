"""What a point costs: its cycles, its resources and the clock it reaches, computed from its structure (hardware.py).

Every number is a property of the technology or of one hardware block: the cycles of a memory request, the LUTs of an
adder, the delay of a path. tests/results/README.md says how each was obtained; tests/factorflow/test_results.py
measures the error of the predictions against what was built.
"""
from __future__ import annotations

import functools
import math

from boards import BOARDS
from targets.rowsplit import flow as F_
from targets.rowsplit.hardware import (AFEED_PACK, ADDS_PER_COL, DRAIN_MIN_ADDERS, FIFO_DEPTH, LANES, MULS_PER_COL,
                                       STREAM_LAST_W, afeed_k, bundles_of, drain_acc_word,
                                       drain_beat, drain_inputs, groups_of, hw_channels, hw_layer, input_pixels, is_chain,
                                       is_flow, knob, layer_dims, lean_drain, link_words, positions, writer_step,
                                       group_modules, out_cols, output_words, column_positions, columns, drains_of,
                                       stored_pixels, turns)

DEFAULT_BOARD = "alveo-u55c"

# ============================================================================ cycles
ROUND_LATENCY_NS = 263.5       # a read request to the HBM and back
XRT_OVERHEAD_US = 235.0        # starting the kernel and seeing it finish, from the host
# ---- the feeders. A request costs the memory's latency and:
LOADER_ROUND = {1: 2.0, 2: 9.01, 4: 17.0}       # activation feeder with "unaligned" memories, by the beats of a request
LOADER_SINGLE = 5.0            # the others: a request of one beat; a longer one, each of its beats, and each step of the
LOADER_START, LOADER_BEAT, LOADER_STEP = 4.0, 3.0, 1.0         # loop that loads them, which takes one beat of a port or several
WFEED_BEAT = 2.0               # weight feeder, requests of one beat
WFEED_LINE, WFEED_HIT, WFEED_PASS = 2.0, 3.0, 2.0       # longer requests: a request, each of its beats, each pass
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
WRITE_LATENCY_NS, WRITE_STATES = 340.0, 4.7     # a write to the HBM and its confirmation; the writer's own cycles around it


def afeed_rate(k: int) -> float:
    """Cycles a position when an iteration streams k: linear in 1/k between the values known, and beyond them."""
    pts = sorted(AFEED_RATE.items())
    (k0, r0), (k1, r1) = pts[:2] if k <= pts[1][0] else pts[-2:]
    return r1 + (r0 - r1) * (1 / k - 1 / k1) / (1 / k0 - 1 / k1)


def weight_beat_cycles(p: dict, tm: float) -> float:
    """Cycles a weight beat of one feeder: one request at a time, each `wline` beats long; tm: the memory's latency."""
    line = p["wline"]
    if line == 1:
        return WFEED_BEAT + tm
    beats_a_pass = group_modules(p) // p["p_w"] * p["cols"]
    return WFEED_HIT + WFEED_PASS / beats_a_pass + (WFEED_LINE + tm) / line


def loader_beats(p: dict) -> int:
    """The beats of each port that one step of the flow's loader takes: one, or one for every bank its pixels are dealt to."""
    banks = AFEED_PACK * knob(p, "col_positions") if knob(p, "afeed_memory") == "parity" else 1
    return max(1, banks // p["masters_per_afeed"])


def narrow_word_cycles(bits: int, inputs: int) -> float:
    levels = max(2, math.ceil(math.log2(inputs)))
    return NARROW_DRAIN_WORD[bits] + NARROW_DRAIN_LEVEL * (levels - 3)


def drain_cycles(p: dict, n_pos: int, passes: int) -> float:
    """Cycles a drain needs for a pass; `passes` of them make a group of output channels, and share its last writes."""
    beats, out_beats = n_pos // drain_beat(p), output_words(p, n_pos)[1]
    body, inputs = knob(p, "drain_body"), drain_inputs(p)
    if body == "flow":
        return n_pos + (FLOW_WRITE_CYCLES * out_beats + FLOW_GROUP_CYCLES) / passes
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
        return 2 * p["groups"]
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


def core(p: dict, wl: dict, mhz: float) -> dict:
    """Every term of the cycle model at a clock, except the output tail: FactorFlow's levels carry these (target.build)."""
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
    load_rounds = nch * math.ceil(input_pixels(p, wl) / (p["masters_per_afeed"] * p["line"]))
    memory = knob(p, "afeed_memory")
    round_cycles = tm + (LOADER_ROUND[p["line"]] if memory == "unaligned" else LOADER_SINGLE if p["line"] == 1 else
                         LOADER_START + p["line"] * (LOADER_BEAT + LOADER_STEP / loader_beats(p)))
    w_beats, per_beat = n_mb * out_cols(p) * C * R * S / LANES, weight_beat_cycles(p, tm)
    n_w_own = w_beats / p["p_w"] * per_beat
    prefetch = min(w_beats, group_modules(p) * FIFO_DEPTH) / p["p_w"] * per_beat
    n_comp, n_load = n_pass * pass_t, load_rounds * round_cycles
    n_w, n_main = main_cycles(n_comp, n_load, n_w_own, prefetch)
    return dict(n_pos=positions(p, wl), n_col=n_pos, n_mb=n_mb, ppg=ppg, n_pass=n_pass, nch=nch, split=split, blocks=blocks, afeed_k=k,
                out_beats=output_words(p, n_pos)[1], grp_pass=grp_pass, afeed_pass=afeed_pass, drain_pass=drain_pass,
                pass_t=pass_t, n_comp=n_comp, tm=tm, load_rounds=load_rounds, round_cycles=round_cycles, n_load=n_load,
                n_w_own=n_w_own, prefetch=prefetch, n_w=n_w, n_main=n_main, drain_adders=drain_adders(p, n_pos, pass_t),
                # a chain's groups end one after the other: paid once
                chain_skew=(CHAIN_START_CYCLES + (G - 2) * (block + CHAIN_HOP_CYCLES)) if is_chain(p) else 0.0,
                t_write=WRITE_LATENCY_NS * 1e-3 * mhz, t_rt=XRT_OVERHEAD_US * mhz)


def write_cycles(p: dict, beats: int, latency: float) -> float:
    """Cycles an output beat takes a writer that stores `beats` of them: its own loop, or the memory's `latency` when the
    writes it may leave unconfirmed are too few to cover it."""
    return max(WRITE_BEAT + WRITE_ITERATION / writer_step(beats), (latency + WRITE_STATES) / knob(p, "write_outstanding"))


def tail(p: dict, wl: dict, c: dict) -> float:
    """Cycles the outputs add to the passes. The columns share p_out memory ports. Where a group's outputs are written while
    its last pass computes them, the array waits when the drains' FIFOs are full, or when a port needs longer for a group
    than the array."""
    joined = output_words(p, c["n_col"])[2]         # the memory words a word of every drain makes
    beats = joined * c["out_beats"]                 # what a port writes of one group of channels
    each = write_cycles(p, beats * c["n_mb"], c["t_write"])
    group, held = beats * each, joined * min(FIFO_DEPTH, c["out_beats"]) * each
    last = c["pass_t"] + (drain_cycles(p, c["n_col"], 1) - c["drain_pass"]) * is_flow(p)      # the pass that writes: its writes are in it alone
    waits = (c["n_mb"] - 1) * max(0.0, group - held - last, group - c["ppg"] * c["pass_t"])
    if is_flow(p):                 # a dummy pass and the words that empty the pipelines; the last group's writes
        n = c["n_col"] + 2 * F_.tail_words(c["n_col"], p["groups"], c["n_pass"], knob(p, "unit_cycles")) + group + waits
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
    """The prediction for the simulation, whose memory answers after `latency` cycles, and without the host's part."""
    c = dict(core(p, wl, latency / (ROUND_LATENCY_NS * 1e-3)), t_write=latency)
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
# ---- the drains, their adders apart; inputs x positions a beat
DRAIN_STREAM_LUT = (97.0, 116.42)               # shipped, writing during the last pass: base, per input x position
DRAIN_DUMP_LUT = (2_282.4, -332.74, 76.957)     # shipped, writing after it: base, per input, per input x position
DRAIN_MIN_LUT = 2_033
DRAIN1_LUT = {16: 2_258, 2: 894}                # shipped, one input: by the positions of an accumulator word
DRAIN_LEAN_LUT = (359.70, 374.05, 8.8447)       # lean: base, per input, per input x position
DRAIN_FLOW_LUT, DRAIN_FLOW_LUT_PER_INPUT = 251.0, 3.25
FLOW_ACC_BITS, SRL_DEPTH, FLOW_ACC_LUT = 64, 32, 64     # the flow drain's accumulator: LUTs used as shift registers; those in DRAIN_FLOW_LUT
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
BANK_WORDS, BANK_BRAM, MIN_BANK_BRAM = 512, 8, 32       # a 512-bit memory: block RAM for each 512 words, and at least
WFEED_LUT = {1: (86.4, 507.1), 4: (112.2, 557.0)}       # requests of one beat, longer: (feeder, each group it feeds)
WFEED_LINE_LUT = 126.0                                  # a beat of the request, kept in a cache of 4 lines
WFEED_REG_LUT, WFEED_REG_LUT_PER_BEAT = -109.6, 140.4   # the feeder, and a beat of the request kept in registers
# ---- the rest
FIFO_LUT, FIFO_LUT_PER_BIT = 20, 296 / 512
MERGE_LUT, WRITER_LUT = 243.125, 890            # a memory word of a step of the merge: it has one for every drains_per_word drains; the writer
TOP_LUT, TOP_LUT_PER_PORT = 740, 100            # the kernel's top level
PLATFORM_LUT, PLATFORM_LUT_PER_PORT = 144_267, 4_525           # outside the kernel: the shell and the memory ports
PAIRED_LUT = 0.128             # every size here is counted after synthesis; the placer then puts this share of them in LUTs that hold two functions
# ---- flip-flops: base, per column, per column and position of a block beyond 8
GRP_FF = {"plain": (3_780.0, 4_098.5, 80.0), "coalesced": (3_196.0, 3_148.0, 80.0), "fused": (3_197.0, 3_020.0, 64.0)}
FLOW_GRP_FF, FLOW_COL_FF, CHAIN_GRP_FF = 2_707.7, 2_627.2, 1.5087       # the last one times the group's
# ... of them: a channel's weights, of this pass, of the next, and of the lanes' second position; and the pairs of a word beyond the first,
# in the word read ahead and at the lanes
FLOW_CHANNEL_FF, FLOW_PAIR_FF = 1_536, 2_048
DRAIN_FF, DRAIN_FF_PER_INPUT_POSITION, DRAIN_MIN_FF = -3_117.0, 221.7, 2_962.0
DRAIN_LEAN_FF = (1_273.0, 165.0, 61.5)          # base, per input, per input x position
DRAIN_FLOW_FF, DRAIN_FLOW_FF_PER_INPUT, DRAIN_FLOW_FF_PER_PAIR = 1_420.0, 182.25, 1.0    # the last one: each pair beyond FLOW_PAIRS
AFEED_FF, AFEED_PORT_FF, WFEED_FF, WFEED_REG_FF, WFEED_REG_FF_PER_BEAT = 7_650, 600, 2_055, 1_380, 1_025
MERGE_FF, WRITER_FF, FIFO_FF, TOP_FF = 11, 3_015, 15, 600        # the merge's for a drain, besides the registers of its words
LINK_REGISTERS, LINK_REGISTER_LUT = 14 / 9, 10      # registers of a link between any two of three regions, on average; a FIFO's early "full"
PLATFORM_FF, PLATFORM_FF_PER_PORT = 159_802, 4_900


def bank_bram(words: int) -> int:
    """Block RAM of an on-chip memory of `words` 512-bit words."""
    return max(MIN_BANK_BRAM, BANK_BRAM * ((1 << max(0, (words - 1).bit_length())) // BANK_WORDS))


def word_bram(words: int) -> float:
    """Block RAM of a memory of `words` 512-bit words that are always read and written whole: 36 bits a block for 1,024 words,
    18 for twice as many."""
    return math.ceil(28.4 * max(1, 1 << max(0, (words - 1).bit_length() - 10))) / 2


def fifo_lut(bits: int) -> float:
    return FIFO_LUT + FIFO_LUT_PER_BIT * bits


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
    if body == "flow":             # the sums of a pass wait in shift registers
        return DRAIN_FLOW_LUT + DRAIN_FLOW_LUT_PER_INPUT * n + FLOW_ACC_BITS * -(-(n_pos // 2 - 1) // SRL_DEPTH) - FLOW_ACC_LUT
    if body == "lean":
        a, i, x = DRAIN_LEAN_LUT
        return a + i * n + x * n * wd
    if is_chain(p):
        return DRAIN1_LUT[2 if drain_acc_word(p) <= 2 else 16]
    if p["stream_last"]:
        return DRAIN_STREAM_LUT[0] + DRAIN_STREAM_LUT[1] * n * wd
    a, i, x = DRAIN_DUMP_LUT
    return max(DRAIN_MIN_LUT, a + i * n + x * n * wd)


def _drain_ff(p: dict, n_pos: int) -> float:
    n, wd, body = drain_inputs(p), drain_beat(p), knob(p, "drain_body")
    if body == "flow":
        # it holds its output word twice, to fill it and to send it
        return DRAIN_FLOW_FF - 2 * (512 - output_words(p, n_pos)[0]) + DRAIN_FLOW_FF_PER_INPUT * n + DRAIN_FLOW_FF_PER_PAIR * (n_pos // 2 - FLOW_PAIRS)
    if body == "lean":
        a, i, x = DRAIN_LEAN_FF
        return a + i * n + x * n * wd
    return max(DRAIN_MIN_FF, DRAIN_FF + DRAIN_FF_PER_INPUT_POSITION * n * wd)


def _afeed(p: dict, words: int, turned: int) -> tuple:
    """An activation feeder that holds `words` pixels. The flow's reads two of them at a time. turned: hardware.turns()."""
    ports, line, flow, memory = p["masters_per_afeed"], p["line"], is_flow(p), knob(p, "afeed_memory")
    more = knob(p, "m_groups") - 1
    if memory == "unaligned":
        return (AFEED_LUT + FEEDER_OUTPUT_LUT * more + ports * (AFEED_PORT_LUT + AFEED_LINE_LUT[line]) + (AFEED_FLOW_LUT if flow else 0), 0,
                (AFEED_PACK * knob(p, "col_positions") if flow else 1) * bank_bram(words) + (ports * LINE_BRAM * line if line > 1 else 0),
                AFEED_FF + FEEDER_OUTPUT_FF * more + ports * AFEED_PORT_FF + (AFEED_FLOW_FF if flow else 0))
    parity, N = memory == "parity", knob(p, "col_positions")
    n = AFEED_PACK * N                              # the memories that give the pixels of a word
    lut, ff = (PARITY_LUT + PARITY_FANOUT_LUT * (more > 1)) * parity, PARITY_FF * parity
    if N > 1:
        lut = WORD_BITS * (N - 1) + 2 * WORD_BITS * N * TURN_LUT[turned] * parity
        ff = -HELD_PAIRS_FF + (2 * WORD_BITS * N + WORD_BITS // 2 * (n - 1)) * parity
    return (FEEDER_LUT + FEEDER_OUTPUT_LUT * more + ports * (FEEDER_PORT_LUT + FEEDER_LINE_LUT[line]) + lut, 0,
            n * word_bram(-(-words // n) if parity else words),
            FEEDER_FF + FEEDER_OUTPUT_FF * more + ports * (FEEDER_PORT_FF + (FEEDER_LINE_FF * line if line > 1 else 0)) + ff)


def module_sizes(p: dict, wl: dict) -> dict:
    """{kind: (LUT, DSP, block RAM, flip-flops) of ONE module}, FIFOs apart. "grpc": a group chained to the one before it.
    A flow group includes its weight pacer and the FIFO between the two."""
    c = core(p, wl, 100)
    G, cols, W, flow = p["groups"], columns(p), p["block_W"], is_flow(p)
    ops, wline = OPERATORS[p["pe"]], p["wline"]
    col = _column_lut(p)
    dsp = MULS_PER_COL * ops["mul"][1] + (ADDS_PER_COL - knob(p, "grp_lut_adders")) * ops["add"][1]
    if flow:
        shared, pairs = cols - p["cols"], knob(p, "col_positions") - 1          # columns without weights of their own, words of more pairs
        grp = (FLOW_GRP_LUT + PACER_LUT + fifo_lut(512) + cols * col, cols * dsp, 0,
               FLOW_GRP_FF + FLOW_COL_FF * cols + PACER_FF - FLOW_CHANNEL_FF * shared + FLOW_PAIR_FF * pairs)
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
                     0 if flow else ACC_BRAM[drain_acc_word(p)], _drain_ff(p, c["n_col"]) + late[1]),
           "afeed": _afeed(p, c["nch"] * stored_pixels(p, wl), turns(p, wl)),
           "wfeed": (per_feeder + per_output * outputs, 0, LINE_BRAM * wline if wline > 1 and not registers else 0,
                     WFEED_REG_FF + WFEED_REG_FF_PER_BEAT * wline if registers else WFEED_FF),
           # it registers every word it reads, and the memory word it makes of several
           "merge": (MERGE_LUT * joined / share, 0, 0, joined * (MERGE_FF + 512 / share * (1 + (share > 1)))), "writer": (WRITER_LUT, 0, 0, WRITER_FF)}
    if knob(p, "port_loaders"):         # a port of the feeder's, in a module of its own
        lut, dsp, bram, ff = out["afeed"]
        ports, line = p["masters_per_afeed"], p["line"]
        port = (FEEDER_PORT_LUT + FEEDER_LINE_LUT[line], FEEDER_PORT_FF + (FEEDER_LINE_FF * line if line > 1 else 0))
        out["afeed"] = (lut - ports * port[0], dsp, bram, ff - ports * port[1])
        out["aload"] = (*port[:1], 0, 0, port[1])
    if is_chain(p):
        out["grpc"] = (grp[0] + cols * (CHAIN_COL_LUT + CHAIN_COL_LUT_PER_W * W + ops["add"][0]), grp[1] + cols * ops["add"][1],
                       0, grp[3] * CHAIN_GRP_FF)
    return out


def platform_lut(bundles):
    """The LUTs outside the kernel, before the placer. Works on arrays."""
    return PLATFORM_LUT + PLATFORM_LUT_PER_PORT * bundles


def whole_device(p: dict, wl: dict, bd=None, size: dict = None) -> dict:
    """{lut, dsp, bram, ff, bundles} of the whole device, shell included, not rounded. size: module_sizes(), if known."""
    bd = bd or BOARDS[DEFAULT_BOARD]
    size, G, cols, bundles = size or module_sizes(p, wl), group_modules(p), drains_of(p), bundles_of(p)
    count = {"grp": 1 if is_chain(p) else G, "grpc": G - 1, "drain": cols, "afeed": p["groups"], "wfeed": p["p_w"],
             "merge": knob(p, "p_out"), "writer": knob(p, "p_out"), "aload": p["groups"] * p["masters_per_afeed"]}
    lut, dsp, bram, ff = (sum(count[k] * s[r] for k, s in size.items()) for r in range(4))
    links = G * columns(p)
    if knob(p, "port_loaders"):
        lut += p["groups"] * p["masters_per_afeed"] * fifo_lut(512)
    if knob(p, "link_registers"):       # on the links whose ends can sit apart: the floorplan, which says which do, comes after the sizes
        apart = ((links, link_words(p)[0]), (G, 512), (p["groups"] * p["masters_per_afeed"] * knob(p, "port_loaders"), 512),
                 (knob(p, "p_out"), 512))
        lut += LINK_REGISTER_LUT * sum(n for n, _ in apart)
        ff += LINK_REGISTERS * sum(n * (bits + 2) for n, bits in apart)
    lut += G * fifo_lut(1024 * knob(p, "col_positions")) + (G + knob(p, "p_out")) * fifo_lut(512) \
        + cols * fifo_lut(512 // knob(p, "drains_per_word")) + links * fifo_lut(link_words(p)[0])
    return {"lut": (1 - PAIRED_LUT) * (lut + platform_lut(bundles) + TOP_LUT + TOP_LUT_PER_PORT * bundles), "dsp": dsp + bd.shell["dsp"],
            "bram": bram + bd.shell["bram"], "bundles": bundles,
            "ff": ff + FIFO_FF * (2 * G + cols + knob(p, "p_out") + links) + TOP_FF + PLATFORM_FF + PLATFORM_FF_PER_PORT * bundles}


def resources(p: dict, wl: dict, bd=None) -> dict:
    """{lut, dsp, bram, ff, bundles} of the whole device, shell included. The clock doesn't change them: the tools copy
    logic only for a clock the kernel can't reach, and FactorFlow never asks for one."""
    return {k: round(round(v, 6)) for k, v in whole_device(p, wl, bd).items()}      # a half stays one, however it was added up


# ============================================================================ the clock
# The path that limits every kernel is an addition: a register, multiplexers, a latency-0 adder, a register, in one cycle.
# Slower units (unit_cycles) have registers inside, and the longest stage of an adder takes its place; the drain's
# accumulation keeps the latency-0 adder, which has two cycles there. Then the long wires matter: a memory port without
# registers, between its module and the memory controller, and, where the links have no registers, the "full" that comes back
# from a FIFO in another region, the start and the reset.
ADDER_LOOP_NS = {"vendor": 7.52, "bambu": 9.77}      # with no multiplexer but the adder's own, in a module alone on the chip
ADDER_STAGE_NS = {3: 3.95, 5: 3.04}                  # the longest stage of a Xilinx adder of so many cycles, in a group alone
CONTROL_NS = 3.74              # a group's state to the thousands of registers it steps, WHOLE_KERNEL_NS apart: nearly all wire. Alone 3.14
HELD_ADDER_NS = 6.91                                 # the accumulation of a flow drain alone: two cycles
PORT_NS = 5.25                 # a memory port without registers, WHOLE_KERNEL_NS apart: it is only in a whole kernel
LINK_NS = 5.6                  # a FIFO's "full" from another region into its writer's control, the start or the reset: the same
MUX_NS = {"group": 0.85, "drain": 0.38}      # one level of multiplexer more: a LUT and its select's net, longer in a group (~50,000 LUTs)
WHOLE_KERNEL_NS = 0.52         # the slowest module of a whole kernel, against one alone
CLOCK_ERROR_NS = 0.44          # the most this law is wrong by (tests/results). A kernel that misses its clock can't be used
CLOCK_STEP = 5                 # MHz: the clocks the card can be set to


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
    if n > 1:
        return [(ADDER_STAGE_NS[n], 1), (CONTROL_NS, 1), (HELD_ADDER_NS, 2), *ports]
    return [(ADDER_LOOP_NS[p["pe"]] + max(MUX_NS[m] * k for m, k in mux_levels(p).items()), 1), *ports]


def clock_of(p: dict, wl: dict, fp: dict = None, error=0.0) -> float:
    """MHz the design reaches if its longest path is `error` ns longer than this law says. It doesn't depend on the
    floorplan fp."""
    return min(1000 * cycles / (ns + WHOLE_KERNEL_NS + error) for ns, cycles in longest_paths(p))


def asked_mhz(p: dict, wl: dict, fp: dict = None) -> int:
    """The clock to ask for: the card's step that the design still reaches if the law is wrong by as much as it can be."""
    return CLOCK_STEP * math.floor(clock_of(p, wl, fp, CLOCK_ERROR_NS) / CLOCK_STEP + 1e-9)
