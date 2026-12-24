"""The row-split pipe family: the hardware FactorFlow can choose from, as a target of design_space.py.

THE HARDWARE. G groups of 16 lanes on the rows, `cols` columns. A group computes one (chunk of 16 channels, tap) pair of
the reduction in each pass, for `cols` output channels at once, and streams the positions of the output, two a cycle. An
activation feeder for each group holds the group's part of the input; weight feeders (p_w of them) bring the weights of
every pass; a drain for each column adds up the groups' sums and accumulates them over the passes; p_out pairs of a merge
and a writer, each for as many columns, bring the results to memory. Every module is its own C program, and FIFOs join them.

THE MAPPING is the hardware's: C, R and S are split over the rows (SARows) and what is left of them is the order of the
passes (ABuf), M over the columns (SACols) and outside everything (DRAM), P and Q are streamed (Acc).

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
    p_w, wline, wline_count        weight feeders, beats of their requests, and how many requests they cache
    p_out               the memory ports the outputs are written through
"""
from __future__ import annotations

import itertools
import math

from boards import BOARDS, get_board as board                       # noqa: F401  (a target gives its boards)
from targets.rowsplit import cost, floorplan
from targets.rowsplit.cost import (DEFAULT_BOARD, asked_mhz, core, main_cycles, predict,        # noqa: F401
                                   resources, simulated_cycles, tail, weight_beat_cycles, whole_device)
from targets.rowsplit.hardware import (ADDS_PER_COL, DRAIN_ACC_WORD, FIFO_DEPTH, KNOB_DEFAULTS, LANES, MULS_PER_COL,
                                       OUTPUT_BEAT_POSITIONS, STREAM_LAST_W, afeed_k, afeed_variants, drain_beat, groups_of,
                                       hw_channels, hw_layer, input_pixels, is_chain, is_flow, knob, layer_dims, lean_drain,
                                       link_words, positions, rows_split)

NAME = "row-split-pipe"


# ============================================================================ the space
def divisors(n: int) -> list:
    return [d for d in range(1, n + 1) if n % d == 0]


def params(wl: dict) -> dict:
    """The space for a layer: {parameter: its values}."""
    pairs = wl["C"] // LANES * wl["R"] * wl["S"] if wl["C"] % LANES == 0 else 1
    ports = BOARDS[DEFAULT_BOARD].fixed_limits["bundles"]
    return {"precision": ["fp32"],
            "groups": divisors(pairs), "cols": list(range(1, wl["M"] + 1)),
            "block_W": [2, *range(8, 65, 2)],
            "line": sorted(cost.LOADER_ROUND), "wline": [1, 4, 8, 16, 32, 64], "masters_per_afeed": [1, 2],
            "p_w": sorted({d for g in divisors(pairs) for d in divisors(g) if d <= ports}),
            "stream_last": [False, True], "pe": ["vendor", "bambu"], "link_bits": [0, *cost.NARROW_DRAIN_WORD],
            "grp_ctrl": ["nd", "flow"], "linear": [False, True], "wline_count": [4, 1], "reduce": ["drain", "chain"],
            "drain_body": ["shipped", "lean", "flow"],
            # these two rewrites only take away: the same cycles, fewer LUTs and registers
            "grp_coalesce": [True], "grp_zero_reset": [True],
            "grp_fuse_write": [False], "grp_lut_adders": [0, 3, 6, 9, 12, 15], "p_out": list(VALUES["p_out"])}


VALUES = {"precision": ("fp32",), "pe": ("vendor", "bambu"), "grp_ctrl": ("nested", "nd", "flow"), "reduce": ("drain", "chain"),
          "drain_body": ("shipped", "lean", "flow"), "wline_count": (4, 1), "masters_per_afeed": (1, 2),
          "line": tuple(cost.LOADER_ROUND), "link_bits": (0, *cost.NARROW_DRAIN_WORD),
          "grp_lut_adders": tuple(range(ADDS_PER_COL + 1)), "p_out": (1, 2, 4, 8),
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
    body, lb, stream = knob(p, "drain_body"), knob(p, "link_bits"), p["stream_last"]
    if wl["C"] % LANES:
        return f"C = {wl['C']} is not a multiple of {LANES}: a pixel's channels fill whole 512-bit words"
    pairs = wl["C"] // LANES * wl["R"] * wl["S"]
    if G < 1 or pairs % G:
        return f"{G} groups do not divide the {pairs} (chunk, tap) pairs: every group runs as many passes"
    if cols < 1 or G * cols * MULS_PER_COL * 2 > BOARDS[DEFAULT_BOARD].device["dsp"]:
        return f"{G} x {cols} columns: more multipliers than the chip has DSPs for"
    if cols % knob(p, "p_out"):
        return f"{p['p_out']} output ports do not divide the {cols} columns: every port writes as many"
    if p["p_w"] < 1 or G % p["p_w"]:
        return f"{p['p_w']} weight feeders do not divide the {G} groups: every feeder feeds as many"
    if p["wline"] not in (1, 2, 4, 8, 16, 32, 64):
        return f"wline = {p['wline']}: a memory request is a power of two of beats, and at most 4 KB (64)"
    if p["wline"] == 1 and knob(p, "wline_count") != 4:
        return "wline_count sizes the cache of requests longer than one beat"
    if knob(p, "grp_lut_adders") and p["pe"] != "vendor":
        return "grp_lut_adders: only Xilinx's adders can be built without DSP"
    # ---- the position flow is one form: every module of it moves one word a position pair
    if (flow, flow) != (body == "flow", W == 2):
        return "grp_ctrl flow, drain_body flow and block_W 2 are one form"
    n_pos = positions(p, wl) if W > 0 else 0
    if flow:
        if not lin or not stream or lb or is_chain(p) or knob(p, "grp_fuse_write"):
            return "the position flow is generated with linear positions, stream_last, whole links, no chain and no fused write"
        if wl["Q"] < 4:
            return f"Q = {wl['Q']}: the flow's activation feeder steps four positions, over the end of at most one row"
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


def key(p: dict) -> str:
    """A short name of the point."""
    flags = (("link_bits", f"link{knob(p, 'link_bits')}"), ("grp_ctrl", knob(p, "grp_ctrl")), ("linear", "lin"),
             ("wline_count", f"lc{knob(p, 'wline_count')}"), ("reduce", "chain"), ("drain_body", knob(p, "drain_body")),
             ("grp_coalesce", "co"), ("grp_lut_adders", f"la{knob(p, 'grp_lut_adders')}"), ("grp_fuse_write", "fw"),
             ("grp_zero_reset", "zr"), ("p_out", f"po{knob(p, 'p_out')}"))
    return "/".join([f"{p['groups']}g{p['cols']}c", f"W{p['block_W']}", f"l{p['line']}", f"lw{p['wline']}", f"m{p['masters_per_afeed']}",
                     f"pw{p['p_w']}", "stream" if p["stream_last"] else "dump", p["pe"]]
                    + [text for k, text in flags if knob(p, k) != KNOB_DEFAULTS[k] and not (is_flow(p) and k == "drain_body")])


# ============================================================================ every point of the space
# A STRUCTURE is a value of every parameter except these, which size a feeder or pick an adder. legal() treats these one
# by one (wline and wline_count together), so a structure is legal if it is with the values below, and then so is each
# legal value of its own.
ARRAY = ("groups", "cols")
SIZING = {"line": 1, "wline": 1, "wline_count": 4, "masters_per_afeed": 1, "p_w": 1, "grp_lut_adders": 0}


def structures(space: dict, wl: dict):
    """The legal structures: dicts of every parameter that is not in SIZING."""
    names = [n for n in space if n not in SIZING]
    for vals in itertools.product(*(space[n] for n in names)):
        q = dict(zip(names, vals))
        if legal({**q, **SIZING}, wl) is None:
            yield q


def axes_of(q: dict, space: dict, wl: dict) -> list:
    """The legal values of structure q on each sizing axis, as the parameters they set; the weight feeders are one axis."""
    def values(*names):
        every = (dict(zip(names, v)) for v in itertools.product(*(space[n] for n in names)))
        return [kw for kw in every if legal({**q, **SIZING, **kw}, wl) is None]
    weights = [{**a, **b} for a in values("wline", "wline_count") for b in values("p_w")]
    return [values("line"), values("masters_per_afeed"), weights, values("grp_lut_adders")]


def points(space: dict, wl: dict):
    """Every legal point of the space, once."""
    for q in structures(space, wl):
        for axes in itertools.product(*axes_of(q, space, wl)):
            p = {**q, **{k: v for a in axes for k, v in a.items()}}
            yield {n: p[n] for n in space}


class Grid:
    """Every legal point of ONE structure at once: .time_ms and .resources as arrays over the sizing axes.

    They are exact because the model is a sum of terms that each depend on the structure and one axis: the terms come from
    whole_device() and core(), never from a copy. The clock is the one no floorplan exceeds, so .time_ms is what the
    design takes at best: the search builds the points that are good enough, and build() knows their floorplan."""
    feeders = {}               # what the weight feeders add is the same for every structure of an array: computed once

    def __init__(self, q: dict, space: dict, wl: dict, bd):
        import numpy as np
        self.space, self.q, self.axes = space, q, axes_of(q, space, wl)
        self.shape = tuple(map(len, self.axes))
        self.points = math.prod(self.shape)
        lines, masters, weights, _ = self.axes
        mhz = asked_mhz({**q, **SIZING}, wl)

        def at(*axes):
            return {**q, **SIZING, **{k: v for a in axes for k, v in a.items()}}
        base = whole_device(at(), wl, bd)

        def extra(axis):
            return np.array([[x[r] - base[r] for r in base] for x in (whole_device(at(v), wl, bd) for v in axis)])
        shared = (tuple(wl.values()), q["groups"], q["cols"], mhz, *(tuple(space[n]) for n in ("wline", "wline_count", "p_w")))
        if shared not in self.feeders:
            rates = [core(at(v), wl, mhz) for v in weights]
            self.feeders[shared] = extra(weights), np.array([[c["n_w_own"], c["prefetch"]] for c in rates]).T
        added, (own, prefetch) = self.feeders[shared]
        input_side = np.array([extra({**v, **m} for m in masters) for v in lines])     # every port has a cache of a line: one axis
        weight_side, last = added, extra(self.axes[3])
        self.resources = {r: v + input_side[:, :, k, None, None] + weight_side[:, k, None] + last[:, k]
                          for k, (r, v) in enumerate(base.items())}
        self.resources = {r: np.rint(np.round(v, 6)) for r, v in self.resources.items()}       # as cost.resources() rounds
        c = core(at(), wl, mhz)
        load = np.array([[core(at(v, m), wl, mhz)["n_load"] for m in masters] for v in lines])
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
    """The layer FactorFlow maps: the output channels in whole groups of cols, as the hardware runs them."""
    return dict(wl, M=hw_channels(wl["M"], p["cols"]))


def split_of(p: dict, wl: dict) -> dict:
    """{level: {dimension: factor}} of the mapping the hardware runs, the loops of a level outermost first."""
    M, C, P, Q, R, S = layer_dims(wl)
    cg, rg, sg = rows_split(layer_dims(wl), p["groups"])
    return {"DRAM": {"M": hw_channels(M, p["cols"]) // p["cols"]}, "ABuf": {"C": C // LANES // cg, "R": R // rg, "S": S // sg},
            "Acc": {"P": P, "Q": Q}, "SACols": {"M": p["cols"]}, "SARows": {"C": LANES * cg, "R": rg, "S": sg}}


def build(p: dict, wl: dict, bd):
    """Point p as a FactorFlow architecture, with the clock of its floorplan. The loops are pinned: they are the hardware."""
    from arch import Arch
    from computations import conv_coupling_with_stride_and_batches as coupling
    from levels import ComputeLevel, FanoutLevel, MemLevel

    fp = floorplan.place(p, wl)
    mhz = asked_mhz(p, wl, fp)
    c, split, G, cols = core(p, wl, mhz), split_of(p, wl), p["groups"], p["cols"]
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
         "buffer_words": G * FIFO_DEPTH * LANES}]
    pixels = (wl["P"] + wl["R"] - 1) * (wl["Q"] + wl["S"] - 1)
    rows = {d: f for d, f in split["SARows"].items() if d == "C" or f > 1}
    levels = [dram,
              memory("ABuf", wl["C"] * pixels, 1e9, ("in",), multiple_buffering=1),
              memory("Acc", cols * c["n_pos"], 2.0 * cols, ("out",), multiple_buffering=1),
              FanoutLevel(name="SACols", mesh=cols, dims=["M"], factors_constraints={"M": cols}),
              FanoutLevel(name="SARows", mesh=LANES * G, dims=list(rows), factors_constraints=rows),
              *(memory(n, 1, 2.0, (x,)) for n, x in (("InRegister", "in"), ("WRegister", "w"), ("OutRegister", "out"))),
              ComputeLevel(name="Compute", mesh=1, compute_energy=1.0, cycles=c["pass_t"] / (wl["P"] * wl["Q"]))]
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
    c, G, cols, W = core(p, wl, mhz), p["groups"], p["cols"], p["block_W"]
    cg, rg, sg = c["split"]
    bits, words = link_words(p)
    la = knob(p, "grp_lut_adders")
    grid = "x".join(map(str, hw_layer(wl["P"], wl["Q"])))
    route = floorplan.routing_of(fp)
    return [
        ("array", f"{LANES * G} rows x {cols} columns = {LANES * G * cols} multiply-accumulate units"),
        ("rows", f"the reductions: {G} groups of {LANES} lanes, C {LANES * cg} x R {rg} x S {sg}"),
        ("columns", f"the outputs: M {cols}; P and Q are streamed, {c['n_pos']} positions a pass "
                    + ("(linear)" if knob(p, "linear") else f"(a {grid} grid)")),
        ("schedule", f"{c['n_mb']} output-channel groups x {c['ppg']} (chunk, tap) pairs = {c['n_pass']} passes of {c['pass_t']:.0f} cycles"),
        ("compute groups", {"nd": "one loop", "nested": "a loop for each block", "flow": "position flow"}[knob(p, "grp_ctrl")]
                           + (", one word a position pair" if is_flow(p) else f", blocks of {W} positions")),
        ("reduction", "a chain of groups" if is_chain(p) else "the drains add the groups' partial sums"),
        ("group to drain links", f"{bits} bits, {words} word(s) a block"),
        ("drains", f"{knob(p, 'drain_body')} body, {c['drain_adders']} adders each, outputs written "
                   + ("during the last pass" if p["stream_last"] else "after the last pass")),
        ("activation feeders", f"{G}, each {p['masters_per_afeed']} memory port(s) of 512 bits, requests of {p['line']} beat(s), "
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
    return simulated_cycles(p, wl, SIM_LATENCY) * LANES * p["groups"] * p["cols"] / XSIM_MAC_CYCLES_PER_S / 3600


def build_shape(p: dict, wl: dict) -> tuple:
    """What point p's modules are for this layer beyond p itself: the values that size hardware or select a branch of a
    generator, with every loop count that only repeats reduced to "once" or "more than once"."""
    c = core(p, wl, 100)
    def many(n): return min(n, 2)
    cols, masters = p["cols"], p["masters_per_afeed"]
    tables, _ = afeed_variants(groups_of(layer_dims(wl), p["groups"])[0])
    regular = [t == [[k, r, s] for k in range(c["nch"]) for r in range(wl["R"]) for s in range(wl["S"])] for t in tables]
    raw, out = c["nch"] * input_pixels(p, wl), c["n_mb"] * cols * c["out_beats"]
    return (c["split"], c["afeed_k"], c["drain_adders"], many(c["n_mb"]), many(c["ppg"]), many(c["nch"]), many(c["blocks"]),
            many(c["out_beats"]), hw_channels(wl["M"], cols) - wl["M"], c["n_pos"] - wl["P"] * wl["Q"],
            hw_layer(wl["P"], wl["Q"])[0] > wl["P"], c["n_pos"] % OUTPUT_BEAT_POSITIONS, raw % masters,
            -(-raw // masters) % p["line"] == 0, c["n_pass"] * p["groups"] // p["p_w"] * cols % p["wline"] == 0,
            len(tables), regular, next(u for u in (8, 4, 2, 1) if out % u == 0))


def check_layer(p: dict, wl: dict) -> tuple:
    """(layer, rule): the layer the simulation runs point p on, the same accelerator in every parameter.

    The smallest layer (fewest cycles) with the full layer's Q, R and S on which the modules are the full layer's
    (build_shape); then P, C and M, in this order, go back to their full size when the simulation stays within
    CHECK_HOURS, so that the counters reach their full width where that is cheap. The smallest layer is kept even when it
    takes longer: a smaller one would not check the same accelerator."""
    want, c = build_shape(p, wl), core(p, wl, 100)
    pad, step = hw_channels(wl["M"], p["cols"]) - wl["M"], LANES * c["split"][0]
    def same(w): return legal(p, w) is None and build_shape(p, w) == want
    def cycles(w): return simulated_cycles(p, w, SIM_LATENCY)
    # 4 chunks a group and 17 groups of output channels reach every alignment build_shape asks for
    small = (dict(wl, C=step * t, M=n * p["cols"] - pad, P=P) for t, n, P in itertools.product(
        range(1, min(c["nch"], 4) + 1), range(1, min(c["n_mb"], 17) + 1), range(1, wl["P"] + 1)))
    w = min((w for w in small if w["M"] > 0 and same(w)), key=cycles, default=dict(wl))
    for d in ("P", "C", "M"):
        full = dict(w, **{d: wl[d]})
        if same(full) and check_hours(p, full) <= CHECK_HOURS:
            w = full
    less = [d for d in ("M", "C", "P") if w[d] != wl[d]]
    return w, (f"the smallest layer on which every module is built as for the full one, with P, C and M at full size where the "
               f"simulation stays within {CHECK_HOURS:g} hours (reduced: {', '.join(less) or 'none'}; {cycles(w):,.0f} cycles, "
               f"about {check_hours(p, w):.1f} hours in xsim)"
               + ("; no smaller layer checks the same accelerator" if check_hours(p, w) > CHECK_HOURS and less else ""))
