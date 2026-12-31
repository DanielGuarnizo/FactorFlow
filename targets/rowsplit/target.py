"""The row-split pipe family: the hardware FactorFlow can choose from, as a target of design_space.py.

THE HARDWARE. G groups of 16 lanes on the rows, `cols` columns (each of them col_positions columns that share the weights). A group computes one (chunk of 16 channels, tap) pair of
the reduction in each pass, for `cols` output channels at once, and streams the positions of the output, two a cycle. An
activation feeder for each group holds the group's part of the input; weight feeders (p_w of them) bring the weights of
every pass; a drain for each column adds up the groups' sums and accumulates them over the passes; p_out pairs of a merge
and a writer, each for as many columns, bring the results to memory. Every module is its own C program, and FIFOs join them.

THE MAPPING is the hardware's: C, R and S are split over the rows (SARows) and what is left of them is the order of the
passes (ABuf), M over the columns (SACols) and outside everything (DRAM), P and Q are streamed (Acc), Q over the columns too.

    hardware.py   what a point is as hardware, for a layer
    cost.py       what that costs: cycles, resources, clock
    floorplan.py  where its modules sit, and what that asks of the chip's routing
    flow.py       the word counts of the position flow
    spec.py       the specification the next step builds from
    this file     the space, the limits of what can be built, FactorFlow's architecture of a point, the simulation's layer

THE PARAMETERS OF A POINT
    precision           fp32
    groups, cols        the array
    block_W             the positions a compute group sums at a time; 2 for the position flow, which has no blocks
    grp_ctrl            the compute group's loops: "nested" (a loop for each block), "nd" (one loop) or "flow" (one word a
                        position pair on every link, nothing waits for a block or a pass to end)
    linear              the positions row after row, two a word across the rows' ends, instead of a padded grid
    link_bits           the width of the group -> drain words; 0: a block a word
    reduce              the drains add up the groups ("drain"), or each group adds the sum of the one before ("chain")
    drain_body          the drain's program: "shipped", "lean" (its adder tree pipelined over the iterations) or "flow"
    stream_last         the outputs are written during a group's last pass instead of after it
    pe, grp_lut_adders  Xilinx's floating-point units or Bambu's; how many of a column's 15 adders are built without DSP
    grp_coalesce, grp_fuse_write, grp_zero_reset      the rewrites of the compute group's Verilog
    line, masters_per_afeed        beats of an activation feeder's memory requests, and its memory ports
    afeed_memory        how the flow's feeder reads two pixels a cycle: two "copies" of its input, or two banks by the "parity"
                        of the address. "unaligned": copies whose C type doesn't state its alignment (worse in every way)
    p_w, wline, wline_count        weight feeders, beats of their requests, and how many requests they cache
    p_out               the memory ports the outputs are written through
    write_outstanding   the writes an output port leaves unconfirmed: enough to cover the memory's latency (32 cost what 16 do)
    unit_cycles         the cycles of an addition and of a multiplication: with registers inside, a faster clock
    port_loaders        every memory port in a small module beside the memory controller, the activation feeders' in loaders of
                        their own, and FIFOs from there to the array: without them the ports limit a fast clock
    m_groups            sets of `groups` compute groups, each set with `cols` output channels and drains of its own; the groups with
                        the same part of the reduction share one activation feeder. The mapping of m_groups times as many
                        columns, in modules small enough to sit in different regions (the position flow only)
    split               which reductions the groups share, "2x3x1": 2 chunks of 16 channels, 3 rows of the filter, 1 of its
                        columns; "": as many chunks as possible, then R, then S (the position flow only)
    link_registers      registers where a link passes from one region to the next, and on the start and the reset of every module:
                        without them these wires limit a fast clock
    col_positions       the columns that share an output channel and its weights: each computes every so many-th pair of positions
    drains_per_word     the drains whose words together make one memory word: more of them, narrower links into a merge
"""
from __future__ import annotations

import itertools
import math

from boards import BOARDS, get_board as board                       # noqa: F401  (a target gives its boards)
from targets.rowsplit import cost, floorplan
from targets.rowsplit import flow as F_
from targets.rowsplit.cost import (DEFAULT_BOARD, asked_mhz, core, main_cycles, predict,        # noqa: F401
                                   resources, simulated_cycles, tail, weight_beat_cycles, whole_device)
from targets.rowsplit.hardware import (AFEED_PACK, ADDS_PER_COL, DRAIN_ACC_WORD, FIFO_DEPTH, KNOB_DEFAULTS, LANES, MULS_PER_COL,
                                       OUTPUT_BEAT_POSITIONS, STREAM_LAST_W, afeed_k, afeed_variants, drain_beat, groups_of,
                                       hw_channels, hw_layer, input_pixels, is_chain, is_flow, knob, layer_dims, lean_drain,
                                       link_words, positions, row_gap, rows_split, group_modules, out_cols, column_positions, columns,
                                       drains_of, output_words)

NAME = "row-split-pipe"


# ============================================================================ the space
def divisors(n: int) -> list:
    return [d for d in range(1, n + 1) if n % d == 0]


def params(wl: dict) -> dict:
    """The space for a layer: {parameter: its values}."""
    pairs = wl["C"] // LANES * wl["R"] * wl["S"] if wl["C"] % LANES == 0 else 1
    ports, dsp = BOARDS[DEFAULT_BOARD].fixed_limits["bundles"], BOARDS[DEFAULT_BOARD].device["dsp"]
    shared = [divisors(n) for n in (pairs // (wl["R"] * wl["S"]), wl["R"], wl["S"])]
    return {"precision": ["fp32"],
            "groups": divisors(pairs), "cols": list(range(1, wl["M"] + 1)),
            "block_W": [2, *range(8, 65, 2)],
            "line": [1, 2, 4, 8, 16, 32], "afeed_memory": ["unaligned", "copies", "parity"], "wline": [1, 4, 8, 16, 32, 64], "masters_per_afeed": [1, 2],
            "p_w": list(range(1, ports + 1)),
            "stream_last": [False, True], "pe": ["vendor", "bambu"], "link_bits": [0, *cost.NARROW_DRAIN_WORD],
            "grp_ctrl": ["nd", "flow"], "linear": [False, True], "wline_count": [4, 1], "reduce": ["drain", "chain"],
            "drain_body": ["shipped", "lean", "flow"],
            # these two rewrites only take away: the same cycles, fewer LUTs and registers
            "grp_coalesce": [True], "grp_zero_reset": [True],
            "grp_fuse_write": [False], "grp_lut_adders": [0, 3, 6, 9, 12, 15], "p_out": list(VALUES["p_out"]),
            "write_outstanding": [32], "unit_cycles": [1, 3, 5], "port_loaders": [False, True],
            "m_groups": list(range(1, min(wl["M"], dsp // (2 * MULS_PER_COL)) + 1)),
            "split": ["", *("x".join(map(str, s)) for s in itertools.product(*shared) if math.prod(s) > 1)],
            "col_positions": list(VALUES["col_positions"]), "link_registers": [False, True],
            "drains_per_word": list(VALUES["drains_per_word"])}


VALUES = {"precision": ("fp32",), "pe": ("vendor", "bambu"), "grp_ctrl": ("nested", "nd", "flow"), "reduce": ("drain", "chain"),
          "drain_body": ("shipped", "lean", "flow"), "wline_count": (4, 1), "masters_per_afeed": (1, 2),
          "line": (1, 2, 4, 8, 16, 32), "afeed_memory": ("unaligned", "copies", "parity"), "link_bits": (0, *cost.NARROW_DRAIN_WORD),
          "grp_lut_adders": tuple(range(ADDS_PER_COL + 1)), "p_out": (1, 2, 4, 8), "write_outstanding": (16, 32),
          "unit_cycles": (1, 3, 5), "port_loaders": (False, True), "col_positions": (1, 2, 4),
          "link_registers": (False, True), "drains_per_word": (1, 2, 4, 8),
          **{k: (False, True) for k in ("stream_last", "linear", "grp_coalesce", "grp_fuse_write", "grp_zero_reset")}}


def legal(p: dict, wl: dict):
    """None if the generator can build point p for this layer, else what stands in the way. Every reason is one of how the
    hardware is made: a design is never refused because of what happened to another."""
    for k, values in VALUES.items():
        if p.get(k, KNOB_DEFAULTS.get(k)) not in values:
            return f"{k} = {p.get(k)!r}: the generator knows {list(values)}"
    for k in ("N", "Pstride", "Qstride", "Rdilation", "Sdilation"):
        if wl.get(k, 1) != 1:
            return f"{k} = {wl[k]}: the generator's loops know no batch, stride or dilation"
    G, cols, W, flow, lin = p["groups"], p["cols"], p["block_W"], is_flow(p), knob(p, "linear")
    K, N, units, wide, split = knob(p, "m_groups"), knob(p, "col_positions"), group_modules(p), columns(p), knob(p, "split")
    body, lb, stream = knob(p, "drain_body"), knob(p, "link_bits"), p["stream_last"]
    if wl["C"] % LANES:
        return f"C = {wl['C']} is not a multiple of {LANES}: a pixel's channels fill whole 512-bit words"
    pairs = wl["C"] // LANES * wl["R"] * wl["S"]
    if G < 1 or pairs % G:
        return f"{G} groups do not divide the {pairs} (chunk, tap) pairs: every group runs as many passes"
    if (K != 1 or split or N != 1) and not flow:
        return "m_groups, split, col_positions: only the position flow's modules are generated for them"
    if knob(p, "drains_per_word") > 1 and not flow:
        return "drains_per_word: only the flow's drains write a part of a memory word"
    if K > 1 and N > 1:
        return "m_groups and col_positions: no activation feeder is generated for several sets of groups and words of more pairs"
    if K < 1 or cols < 1 or units * wide * MULS_PER_COL * 2 > BOARDS[DEFAULT_BOARD].device["dsp"]:
        return f"{units} x {wide} columns: more multipliers than the chip has DSPs for"
    if split and not _splits(split, wl, G):
        return f"split = {split!r}: it takes a divisor of the {wl['C'] // LANES} chunks, of R and of S, and their product is the {G} groups"
    if wide * K % knob(p, "p_out"):
        return f"{p['p_out']} output ports do not divide the {wide * K} columns: every port writes as many"
    if p["p_w"] < 1 or units % p["p_w"]:
        return f"{p['p_w']} weight feeders do not divide the {units} groups: every feeder feeds as many"
    if p["wline"] not in (1, 2, 4, 8, 16, 32, 64):
        return f"wline = {p['wline']}: a memory request is a power of two of beats, and at most 4 KB (64)"
    if p["wline"] == 1 and knob(p, "wline_count") != 4:
        return "wline_count sizes the cache of requests longer than one beat"
    if knob(p, "grp_lut_adders") and p["pe"] != "vendor":
        return "grp_lut_adders: only Xilinx's adders can be built without DSP"
    if knob(p, "unit_cycles") > 1:
        if not flow or p["pe"] != "vendor":
            return "unit_cycles: only the flow's sums can come later, and only Xilinx's units have registers inside"
        if F_.slow_levels(G) is None:
            return f"{G} groups: a level of the drain's tree carries one of them past its adders, whose sums come later"
    memory = knob(p, "afeed_memory")
    if memory == "unaligned" and p["line"] not in cost.LOADER_ROUND:
        return f"line = {p['line']}: a cache of 4 lines in block RAM is made for {list(cost.LOADER_ROUND)} beats"
    if memory != "unaligned" and not flow:
        return "afeed_memory: the other feeders read more than two pixels an iteration, from one memory"
    if memory == "parity" and N == 1 and wl["Q"] % 2 and wl["S"] % 2 == 0:      # with N > 1 its rows are padded
        return "the two pixels of a pair across the end of a row have addresses of the same parity: they need two copies"
    if knob(p, "port_loaders") and not flow:
        return "port_loaders: only the flow's feeders can take their input from a FIFO"
    # ---- the position flow is one form: every module of it moves one word a position pair
    if (flow, flow) != (body == "flow", W == 2):
        return "grp_ctrl flow, drain_body flow and block_W 2 are one form"
    n_pos = column_positions(p, wl) if W > 0 else 0
    if flow:
        if not lin or not stream or lb or is_chain(p) or knob(p, "grp_fuse_write"):
            return "the position flow is generated with linear positions, stream_last, whole links, no chain and no fused write"
        if wl["Q"] < 4:
            return f"Q = {wl['Q']}: the flow's activation feeder steps four positions, over the end of at most one row"
        if wl["Q"] == 5 and N == 1 and n_pos % 4:
            return "Q = 5: the flow's activation feeder can start a pass in the middle of its four positions, and the last would be in the next row"
        if n_pos < OUTPUT_BEAT_POSITIONS // 2:
            return f"{n_pos} positions a pass: the flow's drain writes a pass's last output beat during the next one, which must be long enough"
        if pairs == G:
            return "one pass a group: the flow's drain counts the words that fill the pipelines as a first pass, and would write them out"
        if cols >= n_pos // 2:
            return f"{cols} columns: the flow brings one column's weights with each of the {n_pos // 2} position pairs of a pass"
        return None
    # ---- blocks
    if W < 8 or W % 2:
        return f"block_W = {W}: two positions a cycle, and a block at least as long as the adder tree"
    if afeed_k(p, wl) is None:
        return f"Q = {wl['Q']}: the activation feeder streams two rows of an odd length at a time, which are too long"
    if n_pos % W or (not lin and W % DRAIN_ACC_WORD):
        return f"block_W = {W}: on the grid it divides the {n_pos} positions and holds whole accumulator words of {DRAIN_ACC_WORD}"
    if lb and (lb >= 32 * W or 32 * W % lb):
        return f"link_bits = {lb} does not divide a block of {32 * W} bits into words"
    if knob(p, "grp_fuse_write") and (knob(p, "grp_ctrl") != "nd" or is_chain(p) or lb):
        return "grp_fuse_write: only where the write site does nothing but write one word (nd, no chain, whole links)"
    if is_chain(p) and (G < 2 or knob(p, "grp_ctrl") != "nd" or lb):
        return "a chain needs two groups, the nd loop, and whole links: a block's sums pass on in one word"
    if body == "lean":
        per_iteration = lean_drain(p)["pp"]
        if drain_beat(p) % per_iteration or n_pos // per_iteration < 3:
            return "the lean drain takes whole iterations from a word, and reads a sum two iterations after it was written"
        if stream and n_pos % OUTPUT_BEAT_POSITIONS:
            return "the lean drain writes an output beat when it is full: stream_last needs whole beats"
    elif stream and (drain_beat(p) != n_pos if lin else drain_beat(p) != STREAM_LAST_W):
        return "stream_last: the shipped drain writes outputs as it reads them: a word is an output beat, or a whole linear pass"
    return None


def _splits(split: str, wl: dict, G: int) -> bool:
    """Whether G groups can share the reductions as `split` says."""
    each = [int(x) if x.isdecimal() else 0 for x in split.split("x")]
    return (len(each) == 3 and all(each) and math.prod(each) == G
            and all(n % x == 0 for n, x in zip((wl["C"] // LANES, wl["R"], wl["S"]), each)))


def key(p: dict) -> str:
    """A short name of the point."""
    flags = (("link_bits", f"link{knob(p, 'link_bits')}"), ("grp_ctrl", knob(p, "grp_ctrl")), ("linear", "lin"),
             ("wline_count", f"lc{knob(p, 'wline_count')}"), ("reduce", "chain"), ("drain_body", knob(p, "drain_body")),
             ("grp_coalesce", "co"), ("grp_lut_adders", f"la{knob(p, 'grp_lut_adders')}"), ("grp_fuse_write", "fw"),
             ("grp_zero_reset", "zr"), ("p_out", f"po{knob(p, 'p_out')}"),
             ("write_outstanding", f"wo{knob(p, 'write_outstanding')}"), ("afeed_memory", knob(p, "afeed_memory")),
             ("unit_cycles", f"uc{knob(p, 'unit_cycles')}"), ("port_loaders", "ld"),
             ("m_groups", f"mg{knob(p, 'm_groups')}"), ("split", f"s{knob(p, 'split')}"),
             ("col_positions", f"cp{knob(p, 'col_positions')}"), ("link_registers", "lr"), ("drains_per_word", f"dw{knob(p, 'drains_per_word')}"))
    return "/".join([f"{p['groups']}g{p['cols']}c", f"W{p['block_W']}", f"l{p['line']}", f"lw{p['wline']}", f"m{p['masters_per_afeed']}",
                     f"pw{p['p_w']}", "stream" if p["stream_last"] else "dump", p["pe"]]
                    + [text for k, text in flags if knob(p, k) != KNOB_DEFAULTS[k] and not (is_flow(p) and k == "drain_body")])


# ============================================================================ every point of the space
# A STRUCTURE is a value of every parameter except these, which size a feeder or pick an adder. legal() treats these one
# by one (wline and wline_count together, line and afeed_memory too), so a structure is legal if it is with the values below, and then so is each
# legal value of its own.
ARRAY = ("groups", "cols", "m_groups", "col_positions")
SIZING = {"line": 1, "afeed_memory": "unaligned", "wline": 1, "wline_count": 4, "masters_per_afeed": 1, "p_w": 1, "grp_lut_adders": 0}


# the position flow is one form (legal()), and only it has sets of groups and splits
FLOW_FORM = {"grp_ctrl": "flow", "block_W": 2, "drain_body": "flow", "linear": True, "stream_last": True, "link_bits": 0,
             "reduce": "drain", "grp_fuse_write": False}


def arrays(space: dict, wl: dict) -> list:
    """The array sizes of the space, [{parameter of ARRAY: value}]: those whose multipliers the chip has DSPs for, without sets
    whose every column has one output channel less to compute than it could (with M / m_groups columns they are as fast)."""
    most = BOARDS[DEFAULT_BOARD].device["dsp"] // (2 * MULS_PER_COL)
    return [dict(zip(ARRAY, v)) for v in itertools.product(*(space[n] for n in ARRAY))
            if math.prod(v) <= most and (v[2] == 1 or v[3] == 1 and v[1] <= -(-wl["M"] // v[2]))]


def structures(space: dict, wl: dict):
    """The legal structures: dicts of every parameter that is not in SIZING. A split that is the one of "" is left out."""
    names, layer = [n for n in space if n not in SIZING], layer_dims(wl)
    flow = {**space, **{n: [v for v in space[n] if v == x] for n, x in FLOW_FORM.items()}}
    blocks = {**space, "grp_ctrl": [v for v in space["grp_ctrl"] if v != "flow"],
              **{n: [v for v in space[n] if v == KNOB_DEFAULTS[n]] for n in ("m_groups", "split", "col_positions")}}
    for size in arrays(space, wl):
        for part in (flow, blocks):
            for vals in itertools.product(*([size[n]] if n in ARRAY and size[n] in part[n] else [] if n in ARRAY else part[n]
                                            for n in names)):
                q = dict(zip(names, vals))
                if legal({**q, **SIZING}, wl) is None and not (
                        q["split"] and rows_split(layer, q["groups"], q["split"]) == rows_split(layer, q["groups"])):
                    yield q


def axes_of(q: dict, space: dict, wl: dict) -> list:
    """The legal values of structure q on each sizing axis, as the parameters they set; the weight feeders are one axis."""
    def values(*names):
        every = (dict(zip(names, v)) for v in itertools.product(*(space[n] for n in names)))
        return [kw for kw in every if legal({**q, **SIZING, **kw}, wl) is None]
    weights = [{**a, **b} for a, b in itertools.product(values("wline", "wline_count"), values("p_w"))]
    lines = [v for v in values("line", "afeed_memory") if not is_flow(q) or v["afeed_memory"] != "unaligned"]
    return [lines, values("masters_per_afeed"), weights, values("grp_lut_adders")]


def points(space: dict, wl: dict):
    """Every legal point of the space, once."""
    for q in structures(space, wl):
        for axes in itertools.product(*axes_of(q, space, wl)):
            p = {**q, **{k: v for a in axes for k, v in a.items()}}
            yield {n: p[n] for n in space}


class Grid:
    """Every legal point of ONE structure at once: .time_ms, .resources and .wires as arrays over the sizing axes.

    They are exact because the model is a sum of terms that each depend on the structure and one axis: the terms come from
    whole_device() and core(), never from a copy. The clock is the one no floorplan exceeds, so .time_ms is what the
    design takes at best, and .wires is the least share of the wires that any floorplan takes: the search builds the points
    that are good enough, and build() knows their floorplan."""
    common = {}                # what an axis adds is the same for many structures: computed once for each set of what it depends on

    def __init__(self, q: dict, space: dict, wl: dict, bd):
        import numpy as np
        self.space, self.q, self.axes = space, q, axes_of(q, space, wl)
        self.shape = tuple(map(len, self.axes))
        self.points = math.prod(self.shape)
        lines, masters, weights, _ = self.axes
        mhz = asked_mhz({**q, **SIZING}, wl)

        def at(*axes):
            return {**q, **SIZING, **{k: v for a in axes for k, v in a.items()}}

        def terms(p):
            size = cost.module_sizes(p, wl)
            return {**whole_device(p, wl, bd, size), **dict(enumerate(floorplan.wiring_of(p, size)))}
        base = terms(at())

        def extra(axis):
            return np.array([[x[r] - base[r] for r in base] for x in (terms(at(v)) for v in axis)])

        def once(axis, compute, *depends):
            k = (axis, tuple(wl.values()), *(q[n] for n in ARRAY), mhz, *depends, *(tuple(space[n]) for n in SIZING))
            if k not in self.common:
                self.common[k] = compute()
            return self.common[k]

        def feeding():
            return extra(weights), np.array([[c["n_w_own"], c["prefetch"]] for c in (core(at(v), wl, mhz) for v in weights)]).T

        def loading():             # every port has a cache of a line: one axis with the ports
            return (np.array([extra({**v, **m} for m in masters) for v in lines]),
                    np.array([[core(at(v, m), wl, mhz)["n_load"] for m in masters] for v in lines]))
        ports = knob(q, "port_loaders"), knob(q, "link_registers")
        weight_side, (own, prefetch) = once("weights", feeding, ports)
        input_side, load = once("input", loading, ports, is_flow(q), knob(q, "linear"), positions(q, wl), q["split"])
        last = once("adders", lambda: extra(self.axes[3]), q["pe"], q["grp_ctrl"], q["reduce"], q["unit_cycles"], q["link_registers"])
        self.resources = {r: v + input_side[:, :, k, None, None] + weight_side[:, k, None] + last[:, k]
                          for k, (r, v) in enumerate(base.items())}
        wiring = [self.resources.pop(r) for r in base if isinstance(r, int)]
        self.wires = floorplan.least_wires(*wiring, larger=np.maximum)
        self.resources = {r: np.rint(np.round(v, 6)) for r, v in self.resources.items()}       # as cost.resources() rounds
        c = core(at(), wl, mhz)
        cycles = main_cycles(c["n_comp"], load[..., None], own, prefetch, np.maximum)[1] + tail(at(), wl, c) + c["t_rt"]
        self.time_ms = (cycles / (mhz * 1e3))[..., None]

    def point(self, i: int) -> dict:
        """The point at flat index i of the arrays."""
        p = dict(self.q)
        for axis in reversed(self.axes):
            i, j = divmod(int(i), len(axis))
            p.update(axis[j])
        return {n: p[n] for n in self.space}


def grid(q: dict, space: dict, wl: dict, bd) -> Grid:
    return Grid(q, space, wl, bd)


# ============================================================================ a point as FactorFlow's architecture
def mapped_layer(p: dict, wl: dict) -> dict:
    """The layer FactorFlow maps: the output channels in whole groups of cols, as the hardware runs them, and a row of the
    output in whole groups of col_positions."""
    N = knob(p, "col_positions")
    return dict(wl, M=hw_channels(wl["M"], out_cols(p)), Q=-(-wl["Q"] // N) * N)


def split_of(p: dict, wl: dict) -> dict:
    """{level: {dimension: factor}} of the mapping the hardware runs, the loops of a level outermost first. The Q on the
    columns counts pairs of positions: a column computes the two positions of a pair one after the other, and every N-th
    pair of the sequence. (Where a pass isn't whole words of N pairs, the sequence of the hardware is shorter than whole rows of Q
    rounded up to N, and the cycles of an iteration are the smaller for it.)"""
    M, C, P, Q, R, S = layer_dims(mapped_layer(p, wl))
    cg, rg, sg = rows_split(layer_dims(wl), p["groups"], knob(p, "split"))
    N = knob(p, "col_positions")
    return {"DRAM": {"M": M // out_cols(p)}, "ABuf": {"C": C // LANES // cg, "R": R // rg, "S": S // sg},
            "Acc": {"P": P, "Q": Q // N}, "SACols": {"M": p["cols"], **({"Q": N} if N > 1 else {})},
            "SARows": {"C": LANES * cg, "R": rg, "S": sg, "M": knob(p, "m_groups")}}


def build(p: dict, wl: dict, bd):
    """Point p as a FactorFlow architecture, with the clock of its floorplan. The loops are pinned: they are the hardware."""
    from arch import Arch
    from computations import conv_coupling_with_stride_and_batches as coupling
    from levels import ComputeLevel, FanoutLevel, MemLevel

    fp = floorplan.place(p, wl)
    mhz = asked_mhz(p, wl, fp)
    c, split, G, cols = core(p, wl, mhz), split_of(p, wl), p["groups"], columns(p)
    layer = mapped_layer(p, wl)
    dims = coupling.dims

    def memory(name, size, bandwidth, keeps, **kw):
        loops = split.get(name, {})
        return MemLevel(name=name, size=size, value_access_energy=1.0, read_bandwidth=bandwidth, write_bandwidth=bandwidth,
                        dataflow_constraints=[*loops, *(d for d in dims if d not in loops)],
                        factors_constraints={d: loops.get(d, 1) for d in dims},
                        bypasses=[x for x in ("in", "w", "out") if x not in keeps], **kw)
    dram = memory("DRAM", 2**64 - 1, 1e9, ("in", "w", "out"))
    dram.read_channels = [
        # the input is loaded before the first pass
        {"name": "activations", "operands": ["in"], "bandwidth": 1e9, "words_per_txn": LANES * p["line"],
         "ports": G * p["masters_per_afeed"], "rounds": c["load_rounds"], "extra_latency": c["round_cycles"], "stalls_consumer": True},
        # the weights come during the passes, ahead of them by at most their FIFOs
        {"name": "weights", "operands": ["w"], "bandwidth": p["p_w"] * LANES / weight_beat_cycles(p, 0.0),
         "words_per_txn": LANES * p["wline"], "ports": p["p_w"], "extra_latency": c["tm"], "stalls_consumer": False,
         "buffer_words": group_modules(p) * FIFO_DEPTH * LANES}]
    pixels = (wl["P"] + wl["R"] - 1) * (layer["Q"] + wl["S"] - 1)
    rows = {d: f for d, f in split["SARows"].items() if d == "C" or f > 1}
    levels = [dram,
              memory("ABuf", wl["C"] * pixels, 1e9, ("in",), multiple_buffering=1),
              memory("Acc", drains_of(p) * max(c["n_col"], math.prod(split["Acc"].values())), 2.0 * drains_of(p), ("out",), multiple_buffering=1),
              FanoutLevel(name="SACols", mesh=cols, dims=list(split["SACols"]), factors_constraints=split["SACols"]),
              FanoutLevel(name="SARows", mesh=LANES * group_modules(p), dims=list(rows), factors_constraints=rows),
              *(memory(n, 1, 2.0, (x,)) for n, x in (("InRegister", "in"), ("WRegister", "w"), ("OutRegister", "out"))),
              ComputeLevel(name="Compute", mesh=1, compute_energy=1.0, cycles=c["pass_t"] / math.prod(split["Acc"].values()))]
    a = Arch(levels, coupling=coupling, name=key(p))
    a.resources, a.clock_mhz, a.fixed_cycles = resources(p, wl, bd), mhz, tail(p, wl, c) + c["t_rt"]
    a.wires, a.refused = floorplan.wires_of(fp), floorplan.unroutable(fp)
    return a


def spec(p: dict, wl: dict, bd, record: dict = None, chosen_for: dict = None) -> dict:
    """The full specification of point p (spec.py). chosen_for: the layer the design was chosen for, when wl is the
    simulation's. record: FactorFlow's mapping, which must be the one the hardware runs."""
    from targets.rowsplit.spec import write
    s = write(p, wl, bd, chosen_for or wl)
    if record is not None:
        got = [{"name": lv["name"], "factors": lv.get("factors", {}), "order": lv.get("order", [])} for lv in record["levels"]]
        if got != s["mapping"]["levels"]:
            raise ValueError(f"FactorFlow mapped {key(p)} as {got}, the hardware runs {s['mapping']['levels']}")
    return s


def describe(p: dict, wl: dict) -> list:
    """The point in words, [(what, how)]."""
    fp = floorplan.place(p, wl)
    mhz = asked_mhz(p, wl, fp)
    c, G, cols, W = core(p, wl, mhz), p["groups"], drains_of(p), p["block_W"]
    K, N = knob(p, "m_groups"), knob(p, "col_positions")
    cg, rg, sg = c["split"]
    bits, words = link_words(p)
    la = knob(p, "grp_lut_adders")
    grid = "x".join(map(str, hw_layer(wl["P"], wl["Q"])))
    route = floorplan.routing_of(fp)
    return [
        ("array", f"{LANES * G} rows x {cols} columns = {LANES * G * cols} multiply-accumulate units"),
        ("rows", f"the reductions: {G} groups of {LANES} lanes, C {LANES * cg} x R {rg} x S {sg}"),
        ("columns", f"the outputs: M {out_cols(p)}" + (f", in {K} sets of groups with {p['cols']} columns each" if K > 1 else "")
                    + (f" x {N} pairs of positions, which share the weights" if N > 1 else "") + f"; P and Q are streamed, {c['n_pos']} positions a pass "
                    + ("(linear)" if knob(p, "linear") else f"(a {grid} grid)")),
        ("schedule", f"{c['n_mb']} output-channel groups x {c['ppg']} (chunk, tap) pairs = {c['n_pass']} passes of {c['pass_t']:.0f} cycles"),
        ("compute groups", {"nd": "one loop", "nested": "a loop for each block", "flow": "position flow"}[knob(p, "grp_ctrl")]
                           + ((", one word a position pair" if N == 1 else f", one word for {N} position pairs") if is_flow(p) else f", blocks of {W} positions")),
        ("reduction", "a chain of groups" if is_chain(p) else "the drains add the groups' partial sums"),
        ("group to drain links", f"{bits} bits, {words} word(s) a block"),
        ("drains", f"{knob(p, 'drain_body')} body, {c['drain_adders']} adders each, outputs written "
                   + ("during the last pass" if p["stream_last"] else "after the last pass")),
        ("activation feeders", f"{G}, each {f'for {K} groups, ' if K > 1 else ''}{p['masters_per_afeed']} memory port(s) of 512 bits, requests of {p['line']} beat(s), "
                               f"{c['nch']} chunk(s) buffered"),
        ("weight feeders", f"{p['p_w']}, requests of {p['wline']} beat(s)"
                           + (f", {knob(p, 'wline_count')} request(s) cached" if p["wline"] > 1 else "")),
        ("PEs", ("Xilinx floating-point cores" if p["pe"] == "vendor" else "Bambu's floating-point units")
                + (f", {la} of the {ADDS_PER_COL} adders of a group column in LUTs" if la else "")),
        ("clock", f"{mhz} MHz asked for; the design is predicted to reach {cost.clock_of(p, wl, fp):.1f}"),
        ("floorplan", "of the fullest region: " + ", ".join(f"{r} {route[r]:.0%}" for r in ("lut", "dsp", "bram", "wiring"))
                      + f"; of the fullest boundary: crossings {route['crossings']:.0%}"),
    ]


# ============================================================================ the layer the simulation runs
# How long the simulation of the final Verilog may take before check_layer() stops restoring dimensions to their full size: a
# choice. The simulator's speed falls with the size of the design: (multiply-accumulate units x cycles) a second.
CHECK_HOURS = 2.0
XSIM_MAC_CYCLES_PER_S = 850
SIM_LATENCY = 21               # cycles the simulation's memory takes to answer


def check_hours(p: dict, wl: dict) -> float:
    """Hours the simulation of point p's kernel takes on layer wl."""
    return simulated_cycles(p, wl, SIM_LATENCY) * LANES * group_modules(p) * columns(p) / XSIM_MAC_CYCLES_PER_S / 3600


def build_shape(p: dict, wl: dict) -> tuple:
    """What point p's modules are for this layer beyond p itself: the values that size hardware or select a branch of a
    generator, with every loop count that only repeats reduced to "once" or "more than once"."""
    c = core(p, wl, 100)
    def many(n): return min(n, 2)
    cols, masters = out_cols(p), p["masters_per_afeed"]
    tables, _ = afeed_variants(groups_of(layer_dims(wl), p["groups"], knob(p, "split"))[0])
    regular = [t == [[k, r, s] for k in range(c["nch"]) for r in range(wl["R"]) for s in range(wl["S"])] for t in tables]
    raw, out = c["nch"] * input_pixels(p, wl), c["n_mb"] * knob(p, "p_out") * math.prod(output_words(p, c["n_col"])[1:])
    return (c["split"], c["afeed_k"], c["drain_adders"], many(c["n_mb"]), many(c["ppg"]), many(c["nch"]), many(c["blocks"]),
            many(c["out_beats"]), hw_channels(wl["M"], cols) - wl["M"], c["n_pos"] - wl["P"] * wl["Q"],
            hw_layer(wl["P"], wl["Q"])[0] > wl["P"], c["n_col"] * knob(p, "drains_per_word") % OUTPUT_BEAT_POSITIONS, raw % masters,
            row_gap(p, wl) and (wl["Q"] + wl["S"] - 1) % (AFEED_PACK * knob(p, "col_positions")),
            -(-raw // masters) % p["line"] == 0, c["n_pass"] * group_modules(p) // p["p_w"] * p["cols"] % p["wline"] == 0,
            len(tables), regular, next(u for u in (8, 4, 2, 1) if out % u == 0),
            raw % (2 * knob(p, "col_positions")) if knob(p, "col_positions") > 1 else 0)      # beats left over by the banks of a wide feeder


def check_layer(p: dict, wl: dict) -> tuple:
    """(layer, rule): the layer the simulation runs point p on, the same accelerator in every parameter.

    The smallest layer (fewest cycles) with the full layer's Q, R and S on which the modules are the full layer's
    (build_shape); then P, C and M, in this order, go back to their full size when the simulation stays within
    CHECK_HOURS, so that the counters reach their full width where that is cheap. The smallest layer is kept even when it
    takes longer: a smaller one would not check the same accelerator."""
    want, c = build_shape(p, wl), core(p, wl, 100)
    pad, step = hw_channels(wl["M"], out_cols(p)) - wl["M"], LANES * c["split"][0]
    def same(w): return legal(p, w) is None and build_shape(p, w) == want
    def cycles(w): return simulated_cycles(p, w, SIM_LATENCY)
    # 17 groups of output channels reach every alignment build_shape asks for, and 4 chunks a group almost every one
    def smallest(chunks):
        small = (dict(wl, C=step * t, M=n * out_cols(p) - pad, P=P) for t, n, P in itertools.product(
            chunks, range(1, min(c["n_mb"], 17) + 1), range(1, wl["P"] + 1)))
        return min((w for w in small if w["M"] > 0 and same(w)), key=cycles, default=None)
    w = smallest(range(1, min(c["nch"], 4) + 1)) or smallest(range(5, c["nch"] + 1)) or dict(wl)
    for d in ("P", "C", "M"):
        full = dict(w, **{d: wl[d]})
        if same(full) and check_hours(p, full) <= CHECK_HOURS:
            w = full
    less = [d for d in ("M", "C", "P") if w[d] != wl[d]]
    return w, (f"the smallest layer on which every module is built as for the full one, with P, C and M at full size where the "
               f"simulation stays within {CHECK_HOURS:g} hours (reduced: {', '.join(less) or 'none'}; {cycles(w):,.0f} cycles, "
               f"about {check_hours(p, w):.1f} hours in xsim)"
               + ("; no smaller layer checks the same accelerator" if check_hours(p, w) > CHECK_HOURS and less else ""))
