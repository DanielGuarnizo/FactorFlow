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
from targets.rowsplit.hardware import (ADDS_PER_COL, DRAIN_MIN_ADDERS, FIFO_DEPTH, LANES, MULS_PER_COL,
                                       OUTPUT_BEAT_POSITIONS, STREAM_LAST_W, afeed_k, bundles_of, drain_acc_word,
                                       drain_beat, drain_inputs, groups_of, hw_channels, hw_layer, input_pixels, is_chain,
                                       is_flow, knob, layer_dims, lean_drain, link_words, positions)

DEFAULT_BOARD = "alveo-u55c"

# ============================================================================ cycles
ROUND_LATENCY_NS = 263.5       # a read request to the HBM and back
XRT_OVERHEAD_US = 101.0        # starting the kernel and seeing it finish, from the host
# ---- the feeders. A request costs the memory's latency and:
LOADER_ROUND = {1: 2.0, 2: 9.01, 4: 17.0}       # activation feeder, by the beats of a request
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
WRITE_CYCLES = 2.9044165       # an output beat, once the outputs only wait for the memory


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
    beats_a_pass = p["groups"] // p["p_w"] * p["cols"]
    return WFEED_HIT + WFEED_PASS / beats_a_pass + (WFEED_LINE + tm) / line


def narrow_word_cycles(bits: int, inputs: int) -> float:
    levels = max(2, math.ceil(math.log2(inputs)))
    return NARROW_DRAIN_WORD[bits] + NARROW_DRAIN_LEVEL * (levels - 3)


def drain_cycles(p: dict, n_pos: int, passes: int) -> float:
    """Cycles a drain needs for a pass; `passes` of them make a group of output channels, and share its last writes."""
    beats, out_beats = n_pos // drain_beat(p), -(-n_pos // OUTPUT_BEAT_POSITIONS)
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
    _, ppg, nch, split = groups_of(layer_dims(wl), G)
    n_pos, k = positions(p, wl), afeed_k(p, wl)
    n_mb = hw_channels(M, cols) // cols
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
    round_cycles = tm + LOADER_ROUND[p["line"]]
    w_beats, per_beat = n_mb * cols * C * R * S / LANES, weight_beat_cycles(p, tm)
    n_w_own = w_beats / p["p_w"] * per_beat
    prefetch = min(w_beats, G * FIFO_DEPTH) / p["p_w"] * per_beat
    n_comp, n_load = n_pass * pass_t, load_rounds * round_cycles
    n_w, n_main = main_cycles(n_comp, n_load, n_w_own, prefetch)
    return dict(n_pos=n_pos, n_mb=n_mb, ppg=ppg, n_pass=n_pass, nch=nch, split=split, blocks=blocks, afeed_k=k,
                out_beats=-(-n_pos // OUTPUT_BEAT_POSITIONS), grp_pass=grp_pass, afeed_pass=afeed_pass, drain_pass=drain_pass,
                pass_t=pass_t, n_comp=n_comp, tm=tm, load_rounds=load_rounds, round_cycles=round_cycles, n_load=n_load,
                n_w_own=n_w_own, prefetch=prefetch, n_w=n_w, n_main=n_main, drain_adders=drain_adders(p, n_pos, pass_t),
                # a chain's groups end one after the other: paid once
                chain_skew=(CHAIN_START_CYCLES + (G - 2) * (block + CHAIN_HOP_CYCLES)) if is_chain(p) else 0.0,
                t_rt=XRT_OVERHEAD_US * mhz)


def tail(p: dict, wl: dict, c: dict) -> float:
    """Cycles the outputs add to the passes. The columns share p_out memory ports. Where a group's outputs are written while
    its last pass computes them, the array waits for those the pass doesn't cover, unless the drains' FIFOs hold them."""
    group = p["cols"] / knob(p, "p_out") * c["out_beats"] * WRITE_CYCLES        # a port's outputs of one group of channels
    late = max(0.0, group - c["pass_t"])
    waits = c["n_mb"] - 1 if c["out_beats"] > FIFO_DEPTH else 0         # the groups with another one after them
    if is_flow(p):                 # a dummy pass and the words that empty the pipelines; the last group's writes
        n = c["n_pos"] + 2 * F_.tail_words(c["n_pos"], p["groups"], c["n_pass"]) + group + waits * late
    elif p["stream_last"]:
        n = (waits + 1) * late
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
    c = predict(p, wl, latency / (ROUND_LATENCY_NS * 1e-3))
    return c["n_main"] + c["n_tail"]


# ============================================================================ resources
# (LUT, DSP) of an fp32 unit without registers: the Xilinx cores ("vendor") or Bambu's own
OPERATORS = {"vendor": {"mul": (87, 2), "add": (237, 2)}, "bambu": {"mul": (108, 2), "add": (361, 0)}}
LUT_ADDER_LUT = 120            # a Xilinx adder built without its 2 DSP: LUTs more
# ---- the compute group: LUTs of a column with its Xilinx units, W = 16, and what each parameter changes
GRP_LUT = 750                  # of the group besides its columns
GRP_COL_LUT, GRP_COL_LUT_PER_W = 7_142.93, 47.445
GRP_ND_LUT, GRP_COALESCE_LUT, GRP_NARROW_LUT = -160.0, -195.0, 14.25
GRP_FUSE_LUT_PER_W = 16.0
GRP_ZERO_RESET_LUT, GRP_ZERO_RESET_LUT_PER_W = -438.4, -29.357
CHAIN_COL_LUT, CHAIN_COL_LUT_PER_W = 990.25, 52.625     # a column of a chained group, besides one adder more
FLOW_GRP_LUT, FLOW_COL_LUT = 305.0, 561.0       # the flow group, its units apart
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
BANK_WORDS, BANK_BRAM, MIN_BANK_BRAM = 512, 8, 32       # a 512-bit memory: block RAM for each 512 words, and at least
WFEED_LUT = {1: (86.4, 507.1), 4: (112.2, 557.0)}       # requests of one beat, longer: (feeder, each group it feeds)
WFEED_LINE_LUT = 126.0                                  # a beat of the request, kept in a cache of 4 lines
WFEED_REG_LUT, WFEED_REG_LUT_PER_BEAT = -109.6, 140.4   # the feeder, and a beat of the request kept in registers
# ---- the rest
FIFO_LUT, FIFO_LUT_PER_BIT = 20, 296 / 512
MERGE_LUT, WRITER_LUT = 243.125, 890            # a column of the merge; the writer
TOP_LUT, TOP_LUT_PER_PORT = 740, 100            # the kernel's top level
PLATFORM_LUT, PLATFORM_LUT_PER_PORT = 97_531.2, 2_909.6         # outside the kernel: the shell and the memory ports
# ---- flip-flops: base, per column, per column and position of a block beyond 8
GRP_FF = {"plain": (3_780.0, 4_098.5, 80.0), "coalesced": (3_196.0, 3_148.0, 80.0), "fused": (3_197.0, 3_020.0, 64.0)}
FLOW_GRP_FF, FLOW_COL_FF, CHAIN_GRP_FF = 2_707.7, 2_627.2, 1.5087       # the last one times the group's
DRAIN_FF, DRAIN_FF_PER_INPUT_POSITION, DRAIN_MIN_FF = -3_117.0, 221.7, 2_962.0
DRAIN_LEAN_FF = (1_273.0, 165.0, 61.5)          # base, per input, per input x position
DRAIN_FLOW_FF, DRAIN_FLOW_FF_PER_INPUT, DRAIN_FLOW_FF_PER_PAIR = 1_420.0, 182.25, 1.0    # the last one: each pair beyond FLOW_PAIRS
AFEED_FF, AFEED_PORT_FF, WFEED_FF, WFEED_REG_FF, WFEED_REG_FF_PER_BEAT = 7_650, 600, 2_055, 1_380, 1_025
MERGE_FF, WRITER_FF, FIFO_FF, TOP_FF = 523, 3_015, 15, 600
PLATFORM_FF, PLATFORM_FF_PER_PORT = 159_802, 4_900


def bank_bram(words: int) -> int:
    """Block RAM of an on-chip memory of `words` 512-bit words."""
    return max(MIN_BANK_BRAM, BANK_BRAM * ((1 << max(0, (words - 1).bit_length())) // BANK_WORDS))


def fifo_lut(bits: int) -> float:
    return FIFO_LUT + FIFO_LUT_PER_BIT * bits


def _column_lut(p: dict) -> float:
    """LUTs of one column of a compute group, its floating-point units included."""
    W, ops, ven = p["block_W"], OPERATORS[p["pe"]], OPERATORS["vendor"]
    units = MULS_PER_COL * ops["mul"][0] + ADDS_PER_COL * ops["add"][0]
    extra = knob(p, "grp_lut_adders") * LUT_ADDER_LUT
    if is_flow(p):
        return FLOW_COL_LUT + units + extra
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
        return DRAIN_FLOW_FF + DRAIN_FLOW_FF_PER_INPUT * n + DRAIN_FLOW_FF_PER_PAIR * (n_pos // 2 - FLOW_PAIRS)
    if body == "lean":
        a, i, x = DRAIN_LEAN_FF
        return a + i * n + x * n * wd
    return max(DRAIN_MIN_FF, DRAIN_FF + DRAIN_FF_PER_INPUT_POSITION * n * wd)


def module_sizes(p: dict, wl: dict) -> dict:
    """{kind: (LUT, DSP, block RAM, flip-flops) of ONE module}, FIFOs apart. "grpc": a group chained to the one before it.
    A flow group includes its weight pacer and the FIFO between the two."""
    c = core(p, wl, 100)
    G, cols, W, flow = p["groups"], p["cols"], p["block_W"], is_flow(p)
    ops, line, wline = OPERATORS[p["pe"]], p["line"], p["wline"]
    col = _column_lut(p)
    dsp = MULS_PER_COL * ops["mul"][1] + (ADDS_PER_COL - knob(p, "grp_lut_adders")) * ops["add"][1]
    if flow:
        grp = (FLOW_GRP_LUT + PACER_LUT + fifo_lut(512) + cols * col, cols * dsp, 0,
               FLOW_GRP_FF + FLOW_COL_FF * cols + PACER_FF)
    else:
        a, b, w = GRP_FF["fused" if knob(p, "grp_fuse_write") else "coalesced" if knob(p, "grp_coalesce") else "plain"]
        grp = (GRP_LUT + cols * col, cols * dsp, 0, a + cols * (b + w * (W - 8)))
    copies = 2 if flow else 1      # the flow's feeder reads two positions of its buffer at a time
    ports, joined = p["masters_per_afeed"], cols // knob(p, "p_out")
    outputs = G // p["p_w"]
    per_feeder, per_output = WFEED_LUT[1 if wline == 1 else 4]
    registers = wline > 1 and knob(p, "wline_count") == 1
    if registers:
        per_feeder = WFEED_REG_LUT + WFEED_REG_LUT_PER_BEAT * wline
    elif wline > 1:
        per_feeder += WFEED_LINE_LUT * wline
    out = {"grp": grp,
           "drain": (_drain_lut(p, c["n_pos"]) + c["drain_adders"] * ops["add"][0], c["drain_adders"] * ops["add"][1],
                     0 if flow else ACC_BRAM[drain_acc_word(p)], _drain_ff(p, c["n_pos"])),
           "afeed": (AFEED_LUT + ports * (AFEED_PORT_LUT + AFEED_LINE_LUT[line]) + (AFEED_FLOW_LUT if flow else 0), 0,
                     copies * bank_bram(c["nch"] * input_pixels(p, wl)) + (ports * LINE_BRAM * line if line > 1 else 0),
                     AFEED_FF + ports * AFEED_PORT_FF + (AFEED_FLOW_FF if flow else 0)),
           "wfeed": (per_feeder + per_output * outputs, 0, LINE_BRAM * wline if wline > 1 and not registers else 0,
                     WFEED_REG_FF + WFEED_REG_FF_PER_BEAT * wline if registers else WFEED_FF),
           "merge": (MERGE_LUT * joined, 0, 0, MERGE_FF * joined), "writer": (WRITER_LUT, 0, 0, WRITER_FF)}
    if is_chain(p):
        out["grpc"] = (grp[0] + cols * (CHAIN_COL_LUT + CHAIN_COL_LUT_PER_W * W + ops["add"][0]), grp[1] + cols * ops["add"][1],
                       0, grp[3] * CHAIN_GRP_FF)
    return out


def platform_lut(bundles):
    """The LUTs outside the kernel. Works on arrays."""
    return PLATFORM_LUT + PLATFORM_LUT_PER_PORT * bundles


def whole_device(p: dict, wl: dict, bd=None) -> dict:
    """{lut, dsp, bram, ff, bundles} of the whole device, shell included, not rounded."""
    bd = bd or BOARDS[DEFAULT_BOARD]
    size, G, cols, bundles = module_sizes(p, wl), p["groups"], p["cols"], bundles_of(p)
    count = {"grp": 1 if is_chain(p) else G, "grpc": G - 1, "drain": cols, "afeed": G, "wfeed": p["p_w"],
             "merge": knob(p, "p_out"), "writer": knob(p, "p_out")}
    lut, dsp, bram, ff = (sum(count[k] * s[r] for k, s in size.items()) for r in range(4))
    links = G * cols
    lut += G * fifo_lut(1024) + (G + cols + knob(p, "p_out")) * fifo_lut(512) + links * fifo_lut(link_words(p)[0])
    return {"lut": lut + platform_lut(bundles) + TOP_LUT + TOP_LUT_PER_PORT * bundles, "dsp": dsp + bd.shell["dsp"],
            "bram": bram + bd.shell["bram"], "bundles": bundles,
            "ff": ff + FIFO_FF * (2 * G + cols + knob(p, "p_out") + links) + TOP_FF + PLATFORM_FF + PLATFORM_FF_PER_PORT * bundles}


def resources(p: dict, wl: dict, bd=None) -> dict:
    """{lut, dsp, bram, ff, bundles} of the whole device, shell included. The clock doesn't change them: the tools copy
    logic only for a clock the kernel can't reach, and FactorFlow never asks for one."""
    return {k: round(round(v, 6)) for k, v in whole_device(p, wl, bd).items()}      # a half stays one, however it was added up


# ============================================================================ the clock
# The path that limits every kernel is a loop that takes one cycle: a register, multiplexers, a latency-0 adder, a register.
# Links between regions are never in it: the FIFOs cut them.
ADDER_LOOP_NS = {"vendor": 7.52, "bambu": 9.77}      # with no multiplexer but the adder's own, in a module alone on the chip
MUX_NS = {"group": 0.85, "drain": 0.38}      # one level of multiplexer more: a LUT and its select's net, longer in a group (~50,000 LUTs)
WHOLE_KERNEL_NS = 0.75         # the slowest module of a whole kernel, against one alone
CLOCK_ERROR_NS = 0.59          # the most this law is wrong by (tests/results). A kernel that misses its clock can't be used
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


def clock_of(p: dict, wl: dict, fp: dict = None) -> float:
    """MHz the design reaches. It doesn't depend on the floorplan fp."""
    return 1000 / (ADDER_LOOP_NS[p["pe"]] + max(MUX_NS[m] * n for m, n in mux_levels(p).items()) + WHOLE_KERNEL_NS)


def asked_mhz(p: dict, wl: dict, fp: dict = None) -> int:
    """The clock to ask for: the card's step that the design still reaches if the law is wrong by as much as it can be."""
    return CLOCK_STEP * math.floor(1000 / (1000 / clock_of(p, wl, fp) + CLOCK_ERROR_NS) / CLOCK_STEP)
