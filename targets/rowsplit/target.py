"""The row-split pipe family: the hardware FactorFlow can choose from, as a target of design_space.py.

THE HARDWARE. G groups of 16 lanes on the rows, `cols` columns (each of them col_positions columns that share the weights). A group computes one (chunk of 16 channels, tap) pair of
the reduction in each pass, for `cols` output channels at once, and streams the positions of the output, two a cycle. An
activation feeder for each group holds the group's part of the input; weight feeders (p_w of them) bring the weights of
every pass; a drain for each column adds up the groups' sums and accumulates them over the passes; p_out pairs of a merge
and a writer, each for as many columns, bring the results to memory. Every module is its own C program, and FIFOs join them.

THE MAPPING is the hardware's: C, R and S are split over the rows (SARows) and what is left of them is the order of the
passes (ABuf), M over the columns (SACols) and outside everything (DRAM), P and Q are streamed (Acc), Q over the columns too. P can be
cut into tiles outside everything (DRAM): the memories hold the input and the sums of one of them.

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
    port_streams        a memory port is read and written as the streams it is: a small module writes the requests, of 4 KB, one after
                        the other, and the data go straight into the FIFO of the module that uses them, or come from the module that
                        makes them. Without it a cache of Bambu's asks for a line, waits for it and passes it on, and keeps it in
                        registers or block RAM (line, wline, wline_count)
    shared_ports        the port of an activation feeder brings the weights of a weight feeder too, behind the pixels: they are
                        needed one after the other, and a port takes logic and wires whether it is busy or not
    m_groups            sets of `groups` compute groups, each set with `cols` output channels and drains of its own; the groups with
                        the same part of the reduction share one activation feeder. The mapping of m_groups times as many
                        columns, in modules small enough to sit in different regions (the position flow only)
    split               which reductions the groups share, "2x3x1": 2 chunks of 16 channels, 3 rows of the filter, 1 of its
                        columns; "": as many chunks as possible, then R, then S (the position flow only)
    link_registers      registers where a link passes from one region to the next, and on the start and the reset of every module:
                        without them these wires limit a fast clock
    col_positions       the columns that share an output channel and its weights: each computes every so many-th pair of positions
    fused_sum           a pass adds all the products of an output in one operation that rounds once, instead of trees of fp32 additions
                        in the groups and the drains (src/generator/fused_sum.py: on average its error is the smaller one); the position
                        flow only
    fused_lut_lanes     how many of a column's 16 products make their small part in LUTs instead of in a DSP that two columns share
    drains_per_word     the drains whose words together make one memory word: more of them, narrower links into a merge
    drain_blocks        the sums wait for the next pass in block RAM instead of in LUTs that are shift registers
    narrow_links        a link whose words are needed only every so many cycles brings them in as many pieces, over so many times fewer
                        wires: sums, weights, outputs and the beats of the memory ports, each in what the passes leave time for
    narrow_pixels       the two positions of a pair go from an activation feeder to its groups one after the other, as the PEs use them,
                        over half the wires (the position flow only)
    weights_on_demand   a compute group says for each read of its weights if it takes a word, instead of getting a word for every pair of
                        positions from a module in front of it (the position flow only)
    one_state           the compute groups and the drains of a fused sum take a position in every cycle and nothing in them serves two: their
                        loops have one state (src/generator/one_state.py). Nothing has to choose what a unit adds then, no words fill or empty
                        their pipelines, and Bambu's output needs no rewrite. The pixels come one position after the other, the sums wait in
                        block RAM, and a group takes the weights of a pass while the pass before runs
    one_state_ports     the modules between them and the memory ports have such loops too: the activation feeders, what deals out the beats of a
                        port, and the merges. An activation feeder keeps its pixels in one memory instead of two, and the first pass runs while
                        they come; on a shared port the pixels of each chunk come behind the weights of the first pass that needs them
    strips              the tiles of P: strips of rows of the output, computed one after the other, each by a start of the kernel. The memories
                        hold the rows of the input that one strip needs and its waiting sums, so they are so much smaller; the rows at the border of
                        two strips are read twice, and every strip starts anew
    slower              the clock asked for, in the card's steps below the one the kernel can reach: a slower clock draws less current
"""
from __future__ import annotations

import functools
import itertools
import math

from boards import BOARDS, get_board as board                       # noqa: F401  (a target gives its boards)
from boards.alveo_u55c import CLOCK_MAX, CLOCK_STEP
from design_space import shares_of
from targets.rowsplit import cost, floorplan
from targets.rowsplit import flow as F_
from targets.rowsplit.cost import DEFAULT_BOARD, asked_mhz, core, main_cycles, milliamps, simulated_cycles, tail, weight_beat_cycles, whole_device
from targets.rowsplit.hardware import (AFEED_PACK, ADDS_PER_COL, DRAIN_ACC_WORD, FIFO_DEPTH, KNOB_DEFAULTS, LANES, MULS_PER_COL,
                                       OUTPUT_BEAT_POSITIONS, STREAM_LAST_W, afeed_k, afeed_variants, drain_beat, group_dsps, groups_of,
                                       hw_channels, hw_layer, input_pixels, is_chain, is_flow, knob, layer_dims, lean_drain,
                                       link_words, positions, row_gap, rows_split, group_modules, out_cols, column_positions, columns,
                                       drains_of, output_pieces, output_words, shared_ports, simulated, strip, zero_pass)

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
            # these two rewrites only take away: the same cycles, fewer LUTs and registers, shorter paths
            "grp_coalesce": [True], "grp_zero_reset": [True],
            "grp_fuse_write": [False], "grp_lut_adders": [0, 3, 6, 9, 12, 15], "p_out": list(VALUES["p_out"]),
            "write_outstanding": [32], "unit_cycles": [1, 3, 5], "port_loaders": [False, True], "port_streams": [False, True],
            "m_groups": list(range(1, min(wl["M"], _most_columns(VALUES["fused_lut_lanes"])) + 1)),
            "split": ["", *("x".join(map(str, s)) for s in itertools.product(*shared) if math.prod(s) > 1)],
            "col_positions": list(VALUES["col_positions"]), "link_registers": [False, True],
            "drains_per_word": list(VALUES["drains_per_word"]), "fused_sum": [False, True],
            "fused_lut_lanes": list(VALUES["fused_lut_lanes"]), "drain_blocks": [False, True],
            "narrow_links": [False, True], "narrow_pixels": [False, True], "shared_ports": [False, True],
            "weights_on_demand": [False, True], "one_state": [False, True], "one_state_ports": [False, True],
            # each number of rows that a strip can have, in as few strips as they need
            "strips": sorted({-(-wl["P"] // rows) for rows in range(1, wl["P"] + 1)}),
            "slower": list(range(CLOCK_MAX // CLOCK_STEP))}


VALUES = {"precision": ("fp32",), "pe": ("vendor", "bambu"), "grp_ctrl": ("nested", "nd", "flow"), "reduce": ("drain", "chain"),
          "drain_body": ("shipped", "lean", "flow"), "wline_count": (4, 1), "masters_per_afeed": (1, 2),
          "line": (1, 2, 4, 8, 16, 32), "afeed_memory": ("unaligned", "copies", "parity"), "link_bits": (0, *cost.NARROW_DRAIN_WORD),
          "grp_lut_adders": tuple(range(ADDS_PER_COL + 1)), "p_out": (1, 2, 4, 8), "write_outstanding": (16, 32),
          "unit_cycles": (1, 3, 5), "port_loaders": (False, True), "port_streams": (False, True), "col_positions": (1, 2, 4),
          "link_registers": (False, True), "drains_per_word": (1, 2, 4, 8), "fused_lut_lanes": tuple(range(0, LANES + 1, 8)),
          **{k: (False, True) for k in ("stream_last", "linear", "grp_coalesce", "grp_fuse_write", "grp_zero_reset", "fused_sum", "drain_blocks", "narrow_links", "narrow_pixels",
                                         "shared_ports", "weights_on_demand", "one_state", "one_state_ports")}}


def legal(p: dict, wl: dict):
    """None if the generator can build point p for this layer, else what stands in the way. Every reason is one of how the
    hardware is made: a design is never refused because of what happened to another."""
    return _form(p, wl) or _length(p, wl)


def _form(p: dict, wl: dict):
    """The rules that don't look at how many positions a pass has."""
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
    fused = knob(p, "fused_sum")
    if fused and not (flow and knob(p, "grp_coalesce") and knob(p, "grp_zero_reset")):
        return "fused_sum: only the flow's sums can come later, and its rewrites belong to it"
    if fused and (knob(p, "grp_lut_adders") or knob(p, "unit_cycles") > 1 or p["pe"] != "vendor"):
        return "fused_sum: it has no floating-point units to choose"
    if knob(p, "fused_lut_lanes") and not fused:
        return "fused_lut_lanes: the products of a fused sum"
    one = knob(p, "one_state")
    if one and not (fused and N == 1 and knob(p, "port_streams") and knob(p, "weights_on_demand")):
        return "one_state: the groups and the drains of a fused sum, whose weights come when they take them and whose memory ports are streams"
    if one and (knob(p, "narrow_pixels") or knob(p, "drain_blocks")):
        return "one_state: its pixels go in halves and its sums wait in block RAM whatever narrow_pixels and drain_blocks say"
    if knob(p, "one_state_ports") and not (one and p["masters_per_afeed"] == 1 and knob(p, "afeed_memory") == KNOB_DEFAULTS["afeed_memory"]):
        return "one_state_ports: for groups of one state; an activation feeder stores a pixel and reads another in every cycle, in one memory, from one port"
    if knob(p, "drains_per_word") > 1 and not flow:
        return "drains_per_word: only the flow's drains write a part of a memory word"
    if K > 1 and N > 1:
        return "m_groups and col_positions: no activation feeder is generated for several sets of groups and words of more pairs"
    if K < 1 or cols < 1 or units * (group_dsps(p) if fused else wide * MULS_PER_COL * 2) > BOARDS[DEFAULT_BOARD].device["dsp"]:
        return f"{units} x {wide} columns: more multipliers than the chip has DSPs for"
    if split and not _splits(split, wl, G):
        return f"split = {split!r}: it takes a divisor of the {wl['C'] // LANES} chunks, of R and of S, and their product is the {G} groups"
    if knob(p, "slower") and not 0 < knob(p, "slower") < asked_mhz({**p, "slower": 0}, wl) / CLOCK_STEP:
        return f"slower = {p['slower']}: the card has no clock so many steps of {CLOCK_STEP} MHz below the one the kernel can reach"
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
    if knob(p, "port_streams") and not knob(p, "port_loaders"):
        return "port_streams: the data of a port come through a FIFO, as with port_loaders"
    if knob(p, "shared_ports") and not knob(p, "port_streams"):
        return "shared_ports: a port that is read as a stream brings one thing after the other; Bambu's cache is for one buffer"
    if knob(p, "port_streams") and (p["line"], p["wline"]) != (1, 1):
        return "port_streams: its requests are always 4 KB; line, wline and wline_count size a cache"
    # ---- the position flow is one form: every module of it moves one word a position pair
    if (flow, flow) != (body == "flow", W == 2):
        return "grp_ctrl flow, drain_body flow and block_W 2 are one form"
    if flow:
        if not lin or not stream or lb or is_chain(p) or knob(p, "grp_fuse_write"):
            return "the position flow is generated with linear positions, stream_last, whole links, no chain and no fused write"
        if wl["Q"] < 4 and not knob(p, "one_state_ports"):
            return f"Q = {wl['Q']}: the flow's activation feeder steps four positions, over the end of at most one row"
        return None
    # ---- blocks
    if knob(p, "narrow_links"):
        return "narrow_links: only the flow's modules write a word every so many cycles"
    if knob(p, "narrow_pixels"):
        return "narrow_pixels: only the flow's activation feeder writes a word every two cycles"
    if knob(p, "weights_on_demand"):
        return "weights_on_demand: only the flow's compute group reads its weights in every iteration"
    if knob(p, "drain_blocks"):
        return "drain_blocks: only the flow's drain reads its sums in the order it writes them"
    if W < 8 or W % 2:
        return f"block_W = {W}: two positions a cycle, and a block at least as long as the adder tree"
    if afeed_k(p, wl) is None:
        return f"Q = {wl['Q']}: the activation feeder streams two rows of an odd length at a time, which are too long"
    n_pos = column_positions(p, wl)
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


def _length(p: dict, wl: dict):
    """The rules on how many positions a pass of the position flow has, and so on the strips of rows."""
    n, cols, G, one = knob(p, "strips"), p["cols"], p["groups"], knob(p, "one_state")
    if n < 1 or (n - 1) * -(-wl["P"] // n) >= wl["P"]:
        return f"strips = {n}: the last one would have none of the {wl['P']} rows"
    if n > 1 and not knob(p, "one_state_ports"):
        return "strips: what they make smaller are the memories beside a feeder and a drain of one state; Bambu makes the others itself"
    if not is_flow(p):
        return None
    n_pos = column_positions(p, strip(p, wl))
    if wl["Q"] == 5 and knob(p, "col_positions") == 1 and n_pos % 4 and not knob(p, "one_state_ports"):
        return "Q = 5: the flow's activation feeder can start a pass in the middle of its four positions, and the last would be in the next row"
    if one:
        if n_pos < F_.ONE_STATE_AHEAD:
            return f"{n_pos} positions a pass: a drain has a sum again {F_.ONE_STATE_AHEAD} cycles after it took the one before"
        if n_pos % output_pieces(p):
            return f"{n_pos} positions a pass: the drains of one state write whole output words, of {output_pieces(p)} positions"
        if cols >= n_pos:
            return f"{cols} columns: a group takes the weights of one in each of the {n_pos} cycles of a pass"
        return None
    if n_pos < OUTPUT_BEAT_POSITIONS // 2:
        return f"{n_pos} positions a pass: the flow's drain writes a pass's last output beat during the next one, which must be long enough"
    if wl["C"] // LANES * wl["R"] * wl["S"] == G:
        return "one pass a group: the flow's drain counts the words that fill the pipelines as a first pass, and would write them out"
    if knob(p, "drain_blocks") and F_.held_sums(n_pos, knob(p, "fused_sum")) < 2:
        return f"{n_pos} positions a pass: too few to wait in a FIFO between two passes"
    if cols >= n_pos // 2:
        return f"{cols} columns: the flow brings one column's weights with each of the {n_pos // 2} position pairs of a pass"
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
             ("unit_cycles", f"uc{knob(p, 'unit_cycles')}"), ("port_loaders", "ld"), ("port_streams", "rs"),
             ("m_groups", f"mg{knob(p, 'm_groups')}"), ("split", f"s{knob(p, 'split')}"),
             ("col_positions", f"cp{knob(p, 'col_positions')}"), ("link_registers", "lr"), ("drains_per_word", f"dw{knob(p, 'drains_per_word')}"), ("fused_sum", "fused"),
             ("fused_lut_lanes", f"fl{knob(p, 'fused_lut_lanes')}"), ("drain_blocks", "db"),
             ("narrow_links", "nl"), ("narrow_pixels", "np"), ("shared_ports", "sp"), ("weights_on_demand", "wd"), ("one_state", "os"), ("one_state_ports", "op"),
             ("strips", f"st{knob(p, 'strips')}"), ("slower", f"sl{knob(p, 'slower')}"))
    return "/".join([f"{p['groups']}g{p['cols']}c", f"W{p['block_W']}", f"l{p['line']}", f"lw{p['wline']}", f"m{p['masters_per_afeed']}",
                     f"pw{p['p_w']}", "stream" if p["stream_last"] else "dump", p["pe"]]
                    + [text for k, text in flags if knob(p, k) != KNOB_DEFAULTS[k] and not (is_flow(p) and k == "drain_body")])


# ============================================================================ every point of the space
# A STRUCTURE is a value of every parameter except these, which size a feeder or pick an adder. legal() treats these one
# by one (wline and wline_count together, line and afeed_memory too), so a structure is legal if it is with the values below, and then so is each
# legal value of its own.
ARRAY = ("groups", "cols", "m_groups", "col_positions")
SIZING = {"line": 1, "afeed_memory": "unaligned", "wline": 1, "wline_count": 4, "masters_per_afeed": 1, "p_w": 1, "grp_lut_adders": 0,
          "fused_lut_lanes": 0, "drain_blocks": False, "narrow_links": False, "narrow_pixels": False, "shared_ports": False, "slower": 0}


# the position flow is one form (legal()), and only it has these: elsewhere they keep their defaults
FLOW_FORM = {"grp_ctrl": "flow", "block_W": 2, "drain_body": "flow", "linear": True, "stream_last": True, "link_bits": 0,
             "reduce": "drain", "grp_fuse_write": False}
# ... and this only takes away, as grp_coalesce does: a flow without it is legal, but never the better one
FLOW_BEST = {"weights_on_demand": True}
FLOW_ONLY = ("m_groups", "split", "col_positions", "unit_cycles", "port_loaders", "port_streams", "drains_per_word", "fused_sum",
             "weights_on_demand", "one_state", "one_state_ports", "strips")
# more strips only make the memories smaller. The search (search.py) knows from Grid.least_ms what any number of them can reach at best
SAVES = ("strips", ("bram",))


def _most_columns(lut_lanes) -> int:
    """The columns the chip has DSPs for: two a product, or for a fused sum with so many lanes of LUTs those of a pair of columns."""
    least = 2 * MULS_PER_COL if lut_lanes is None else group_dsps({"cols": 2, "fused_lut_lanes": max(lut_lanes)}) / 2
    return int(BOARDS[DEFAULT_BOARD].device["dsp"] // least)


def arrays(space: dict, wl: dict) -> list:
    """The array sizes of the space, [{parameter of ARRAY: value}]: those whose multipliers the chip has DSPs for, without sets
    whose every column has one output channel less to compute than it could (with M / m_groups columns they are as fast)."""
    most = _most_columns(space.get("fused_lut_lanes", [0]) if any(space.get("fused_sum", [False])) else None)
    return [dict(zip(ARRAY, v)) for v in itertools.product(*(space[n] for n in ARRAY))
            if math.prod(v) <= most and (v[2] == 1 or v[3] == 1 and v[1] <= -(-wl["M"] // v[2]))]


def structures(space: dict, wl: dict):
    """The legal structures: dicts of every parameter that is not in SIZING, those that differ only in their strips one after the other.
    A split that is the one of "" is left out."""
    names, layer = [n for n in space if n not in SIZING and n != "strips"], layer_dims(wl)
    flow = {**space, **{n: [v for v in space[n] if v == x] for n, x in FLOW_FORM.items()},
            **{n: [x] if x in space[n] else space[n] for n, x in FLOW_BEST.items()}}
    blocks = {**space, "grp_ctrl": [v for v in space["grp_ctrl"] if v != "flow"],
              **{n: [v for v in space[n] if v == KNOB_DEFAULTS[n]] for n in FLOW_ONLY}}
    for size in [] if wl["C"] % LANES else arrays(space, wl):
        for part in (flow, blocks):
            for vals in itertools.product(*([size[n]] if n in ARRAY and size[n] in part[n] else [] if n in ARRAY else part[n]
                                            for n in names)):
                q = dict(zip(names, vals))
                if _form({**q, **SIZING}, wl) is None and not (
                        q["split"] and rows_split(layer, q["groups"], q["split"]) == rows_split(layer, q["groups"])):
                    yield from (x for x in ({**q, "strips": n} for n in space["strips"]) if _length({**x, **SIZING}, wl) is None)


def axes_of(q: dict, space: dict, wl: dict) -> list:
    """The legal values of structure q on each sizing axis, as the parameters they set; the weight feeders are one axis. Where pixels come between
    their weights, the time that these take depends on whether links are narrow, too."""
    def values(*names):
        every = (dict(zip(names, v)) for v in itertools.product(*(space[n] for n in names)))
        return [kw for kw in every if legal({**q, **SIZING, **kw}, wl) is None]
    narrow = ["narrow_links"]
    feeders, others = (narrow, []) if knob(q, "one_state_ports") else ([], narrow)
    weights = [{**a, **b} for a, b in itertools.product(values("wline", "wline_count"), values("p_w", "shared_ports", *feeders))]
    lines = [v for v in values("line", "afeed_memory") if not is_flow(q) or knob(q, "one_state_ports") or v["afeed_memory"] != "unaligned"]
    return [lines, values("masters_per_afeed"), weights, values("grp_lut_adders", "fused_lut_lanes", "drain_blocks", *others, "narrow_pixels")]


def points(space: dict, wl: dict):
    """Every legal point of the space, once, without the clocks that only cost time (Grid)."""
    for q in structures(space, wl):
        for axes in itertools.product(*Grid(q, space, wl, BOARDS[DEFAULT_BOARD]).axes):
            p = {**q, **{k: v for a in axes for k, v in a.items()}}
            yield {n: p[n] for n in space}


class Grid:
    """Every legal point of ONE structure at once: .time_ms, .resources and .wires as arrays over the clocks and the sizing axes.

    They are exact because the model is a sum of terms that each depend on the structure and one axis: the terms come from
    whole_device() and core(), never from a copy. The clock is the one no floorplan exceeds, so .time_ms is what the
    design takes at best, and .wires is the least share of the wires that any floorplan takes: the search builds the points
    that are good enough, and build() knows their floorplan. .least_ms is a time that the structure doesn't beat in as many strips or more:
    without the rows that these strips have below the layer's, and without the waits for the outputs that the FIFOs of more starts can take in."""
    common = {}                # what an axis adds is the same for many structures: computed once for each set of what it depends on

    def __init__(self, q: dict, space: dict, wl: dict, bd):
        import numpy as np
        axes = axes_of(q, space, wl)
        rows, wl = wl["P"], strip(q, wl)
        lines, masters, weights, _ = axes

        def at(*values):
            return {**q, **SIZING, **{k: v for a in values for k, v in a.items()}}
        top = asked_mhz(at(), wl)

        def terms(p):
            size = cost.module_sizes(p, wl)
            return {**whole_device(p, wl, bd, size), **dict(enumerate(floorplan.wiring_of(p, wl, size)))}
        base = terms(at())

        def extra(axis):
            return np.array([[x[r] - base[r] for r in base] for x in (terms(at(v)) for v in axis)])

        def once(axis, compute, *depends):
            k = (axis, tuple(wl.values()), *(q[n] for n in ARRAY), top, *depends, *(tuple(space[n]) for n in SIZING))
            if k not in self.common:
                self.common[k] = compute()
            return self.common[k]

        def sharing():             # the ports that the feeders share are the only thing that depends on both of these axes: on their number
            more = np.array([[shared_ports(at(m, v)) - shared_ports(at(v)) for v in weights] for m in masters])
            if not more.any():
                return 0.0
            i, j = np.unravel_index(more.argmax(), more.shape)
            both, m, v = (terms(at(*values)) for values in ((masters[i], weights[j]), (masters[i],), (weights[j],)))
            return more[:, :, None] * np.array([both[r] - m[r] - v[r] + base[r] for r in base]) / more[i, j]
        ports = knob(q, "port_loaders"), knob(q, "port_streams"), knob(q, "link_registers"), knob(q, "one_state"), knob(q, "one_state_ports") and (q["split"],)
        written = knob(q, "one_state_ports") and (knob(q, "p_out"), knob(q, "drains_per_word"))         # there narrow links, and so what the outputs go in, are on this axis
        read = is_flow(q), knob(q, "linear"), positions(q, wl), q["split"]
        weight_side = once("weights", lambda: extra(weights), ports, written)
        shared = once("shared", sharing, ports) + np.zeros((len(masters), len(weights), len(base)))
        input_side = once("input", lambda: np.array([extra({**v, **m} for m in masters) for v in lines]), ports, *read)      # every port has a cache of a line
        last = once("adders", lambda: extra(axes[3]), q["pe"], q["grp_ctrl"], q["reduce"], q["unit_cycles"], knob(q, "fused_sum"), ports,
                    knob(q, "p_out"), knob(q, "drains_per_word"))
        self.resources = {r: v + input_side[:, :, k, None, None] + weight_side[:, k, None] + last[:, k] + shared[None, :, :, None, k]
                          for k, (r, v) in enumerate(base.items())}
        wiring = [self.resources.pop(r) for r in base if isinstance(r, int)]
        self.wires = floorplan.least_wires(*wiring, larger=np.maximum)

        # the clocks: a slower one only saves current. Where that isn't the largest share, a step more only costs time. (What more strips save may be the largest here)
        others = [v for r, v in shares_of(self.resources, bd).items() if r not in ("milliamps", *SAVES[1])]
        least = np.min(functools.reduce(np.maximum, others), initial=math.inf)
        slower, drawn = [], []
        for v in ({"slower": n} for n in space["slower"]):
            if drawn and drawn[-1] <= least * bd.fixed_limits["milliamps"] or legal(at(v), {**wl, "P": rows}):
                break
            slower.append(v)
            drawn.append(milliamps(at(v), wl))
        self.resources["milliamps"] = np.reshape(drawn, (-1, 1, 1, 1, 1))
        self.resources = {r: np.rint(np.round(v, 6)) for r, v in self.resources.items()}       # as cost.resources() rounds
        self.space, self.q, self.axes = space, q, [slower, *axes]
        self.shape = tuple(map(len, self.axes))
        self.points = math.prod(self.shape)

        def times(mhz):            # of every design at this clock: as they are, and without the waits for the outputs
            own, prefetch, late, first = once("weights' time", lambda: np.array([[c["n_w_own"], c["prefetch"], c["late"], cost.first_weights(at(v), c)]
                                                                                 for v in weights for c in (core(at(v), wl, mhz),)]).T, mhz, ports, written)
            load = once("input's time", lambda: np.array([[c["n_load"] - c["late"] for m in masters for c in (core(at(v, m), wl, mhz),)] for v in lines]),
                        mhz, ports, *read)
            c = core(at(), wl, mhz)
            start = np.array([[cost.start_us(at(m, v)) * mhz for v in weights] for m in masters])
            cycles = main_cycles(c["n_comp"], load[..., None] + late, own, prefetch, np.maximum)[1] + first + start
            return [knob(q, "strips") * ((cycles + tail(at(), wl, c, fifo)) / (mhz * 1e3))[..., None] for fifo in (FIFO_DEPTH, math.inf)]
        self.time_ms, least_ms = (np.stack(t) for t in zip(*(times(asked_mhz(at(v), wl)) for v in slower)))
        self.least_ms = least_ms * rows / (knob(q, "strips") * wl["P"])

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
    """The layer FactorFlow maps: the output channels in whole groups of cols, as the hardware runs them, a row of the
    output in whole groups of col_positions, and the rows in whole strips."""
    N = knob(p, "col_positions")
    return dict(wl, M=hw_channels(wl["M"], out_cols(p)), P=knob(p, "strips") * strip(p, wl)["P"], Q=-(-wl["Q"] // N) * N)


def split_of(p: dict, wl: dict) -> dict:
    """{level: {dimension: factor}} of the mapping the hardware runs, the loops of a level outermost first. The Q on the
    columns counts pairs of positions: a column computes the two positions of a pair one after the other, and every N-th
    pair of the sequence. (Where a pass isn't whole words of N pairs, the sequence of the hardware is shorter than whole rows of Q
    rounded up to N, and the cycles of an iteration are the smaller for it.)"""
    M, C, P, Q, R, S = layer_dims(mapped_layer(p, wl))
    cg, rg, sg = rows_split(layer_dims(wl), p["groups"], knob(p, "split"))
    N, n = knob(p, "col_positions"), knob(p, "strips")
    return {"DRAM": {**({"P": n} if n > 1 else {}), "M": M // out_cols(p)}, "ABuf": {"C": C // LANES // cg, "R": R // rg, "S": S // sg},
            "Acc": {"P": P // n, "Q": Q // N}, "SACols": {"M": p["cols"], **({"Q": N} if N > 1 else {})},
            "SARows": {"C": LANES * cg, "R": rg, "S": sg, "M": knob(p, "m_groups")}}


def resources(p: dict, wl: dict, bd=None) -> dict:
    """What point p needs of the board (cost.resources())."""
    return cost.resources(p, strip(p, wl), bd)


def build(p: dict, wl: dict, bd):
    """Point p as a FactorFlow architecture, with the clock of its floorplan. The loops are pinned: they are the hardware."""
    from arch import Arch
    from computations import conv_coupling_with_stride_and_batches as coupling
    from levels import ComputeLevel, FanoutLevel, MemLevel

    split, layer, need = split_of(p, wl), mapped_layer(p, wl), resources(p, wl, bd)
    n, wl = knob(p, "strips"), strip(p, wl)         # every strip loads its input, runs its passes and writes its outputs
    fp = floorplan.place(p, wl)
    mhz = asked_mhz(p, wl, fp)
    c, G, cols = core(p, wl, mhz), p["groups"], columns(p)
    dims = coupling.dims

    def memory(name, size, bandwidth, keeps, **kw):
        loops = split.get(name, {})
        return MemLevel(name=name, size=size, value_access_energy=1.0, read_bandwidth=bandwidth, write_bandwidth=bandwidth,
                        dataflow_constraints=[*loops, *(d for d in dims if d not in loops)],
                        factors_constraints={d: loops.get(d, 1) for d in dims},
                        bypasses=[x for x in ("in", "w", "out") if x not in keeps], **kw)
    dram = memory("DRAM", 2**64 - 1, 1e9, ("in", "w", "out"))
    dram.read_channels = [
        # the input is loaded before the first pass, or while the first passes run, which are the later for it
        {"name": "activations", "operands": ["in"], "bandwidth": 1e9, "words_per_txn": LANES * p["line"],
         "ports": G * p["masters_per_afeed"], "rounds": n * c["load_rounds"], "extra_latency": c["round_cycles"] + c["late"], "stalls_consumer": True},
        # the weights come during the passes, ahead of them by at most their FIFOs, or behind the pixels of the same port
        {"name": "weights", "operands": ["w"], "bandwidth": p["p_w"] * LANES / weight_beat_cycles(p, 0.0, c["port_cycles"]),
         "words_per_txn": LANES * p["wline"], "ports": p["p_w"], "extra_latency": 0.0 if knob(p, "port_streams") else c["tm"], "stalls_consumer": False,
         "buffer_words": n * c["prefetch"] * p["p_w"] * LANES / weight_beat_cycles(p, 0.0, c["port_cycles"]) if knob(p, "one_state_ports") else
                         0 if shared_ports(p) else group_modules(p) * FIFO_DEPTH * LANES,
         # a pass of zeros at the end, and the pixels that come between the weights
         "extra_words": n * (zero_pass(p) * group_modules(p) * p["cols"] * LANES + cost.pixels_between(p, wl, c["nch"]) * p["p_w"] * LANES)}]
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
    a.resources, a.clock_mhz, a.fixed_cycles = need, mhz, n * (tail(p, wl, c) + c["t_rt"])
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
    n, wl = knob(p, "strips"), strip(p, wl)
    fp = floorplan.place(p, wl)
    mhz = asked_mhz(p, wl, fp)
    c, G, cols, W = core(p, wl, mhz), p["groups"], drains_of(p), p["block_W"]
    K, N = knob(p, "m_groups"), knob(p, "col_positions")
    cg, rg, sg = c["split"]
    bits, words = link_words(p)
    la, one = knob(p, "grp_lut_adders"), knob(p, "one_state")
    grid = "x".join(map(str, hw_layer(wl["P"], wl["Q"])))
    route = floorplan.routing_of(fp)
    return [
        ("array", f"{LANES * G} rows x {cols} columns = {LANES * G * cols} multiply-accumulate units"),
        ("rows", f"the reductions: {G} groups of {LANES} lanes, C {LANES * cg} x R {rg} x S {sg}"),
        ("columns", f"the outputs: M {out_cols(p)}" + (f", in {K} sets of groups with {p['cols']} columns each" if K > 1 else "")
                    + (f" x {N} pairs of positions, which share the weights" if N > 1 else "") + f"; P and Q are streamed, {c['n_pos']} positions a pass "
                    + ("(linear)" if knob(p, "linear") else f"(a {grid} grid)")),
        ("schedule", f"{c['n_mb']} output-channel groups x {c['ppg']} (chunk, tap) pairs = {c['n_pass']} passes of {c['pass_t']:.0f} cycles"
                     + (f", in each of {n} strips of {wl['P']} rows" if n > 1 else "")),
        ("compute groups", {"nd": "one loop", "nested": "a loop for each block", "flow": "position flow"}[knob(p, "grp_ctrl")]
                           + (" in a loop of one state, a word and a position a cycle" if one else (", one word a position pair" if N == 1 else f", one word for {N} position pairs") if is_flow(p) else f", blocks of {W} positions")),
        ("reduction", "a chain of groups" if is_chain(p) else "the drains add the groups' partial sums"),
        ("group to drain links", f"{bits} bits, {words} word(s) a block"),
        ("drains", ("a loop of one state, " if one else f"{knob(p, 'drain_body')} body, ") + ("one sum of all the groups" if knob(p, "fused_sum") else f"{c['drain_adders']} adders each") + ", outputs written "
                   + ("during the last pass" if p["stream_last"] else "after the last pass")),
        ("activation feeders", f"{G}, each {f'for {K} groups, ' if K > 1 else ''}{p['masters_per_afeed']} memory port(s) of 512 bits, requests of {p['line']} beat(s), "
                               f"{c['nch']} chunk(s) buffered"),
        ("weight feeders", f"{p['p_w']}, requests of {p['wline']} beat(s)"
                           + (f", {knob(p, 'wline_count')} request(s) cached" if p["wline"] > 1 else "")),
        ("PEs", f"the products of a pass added in one operation that rounds once; {knob(p, 'fused_lut_lanes')} of a column's {LANES} without a shared DSP"
         if knob(p, "fused_sum") else
         ("Xilinx floating-point cores" if p["pe"] == "vendor" else "Bambu's floating-point units")
         + (f", {la} of the {ADDS_PER_COL} adders of a group column in LUTs" if la else "")),
        ("clock", f"{mhz} MHz asked for; the design is predicted to reach {cost.clock_of(p, wl, fp):.1f}"),
        ("floorplan", "of the fullest region: " + ", ".join(f"{r} {route[r]:.0%}" for r in floorplan.RESOURCES if route[r])
                      + f"; of the fullest boundary: crossings {route['crossings']:.0%}"),
    ]


# ============================================================================ the layer the simulation runs
# How long the simulation of the final Verilog may take before check_layer() stops restoring dimensions to their full size: a
# choice. The simulator's speed falls with the size of the design: (multiply-accumulate units x cycles) a second.
CHECK_HOURS = 2.0
XSIM_MAC_CYCLES_PER_S = 850
SIM_LATENCY = 21               # cycles the simulation's memory takes to answer


def all_cycles(p: dict, wl: dict) -> float:
    """The cycles of all the starts of the kernel in the simulation."""
    return knob(p, "strips") * simulated_cycles(p, strip(p, wl), SIM_LATENCY)


def check_hours(p: dict, wl: dict) -> float:
    """Hours the simulation of point p's kernel takes on layer wl."""
    return all_cycles(p, wl) * LANES * group_modules(p) * columns(p) / XSIM_MAC_CYCLES_PER_S / 3600


def build_shape(p: dict, wl: dict) -> tuple:
    """What point p's modules are for this layer beyond p itself: the values that size hardware or select a branch of a
    generator, with every loop count that only repeats reduced to "once" or "more than once"."""
    wl = strip(p, wl)                                # how many there are, and what the last one lacks, only the host knows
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
    want, c, layer, few = build_shape(p, wl), core(p, strip(p, wl), 100), wl, simulated(p)
    if few is not p:                                 # strips like the design's, but fewer
        p, wl = few, dict(wl, P=few["strips"] * strip(p, wl)["P"])
    pad, step = hw_channels(wl["M"], out_cols(p)) - wl["M"], LANES * c["split"][0]
    def same(w): return legal(p, w) is None and build_shape(p, w) == want
    def cycles(w): return all_cycles(p, w)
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
    less = [d for d in ("M", "C", "P") if w[d] != layer[d]]
    return w, (f"the smallest layer on which every module is built as for the full one, with P, C and M at full size where the "
               f"simulation stays within {CHECK_HOURS:g} hours (reduced: {', '.join(less) or 'none'}; {cycles(w):,.0f} cycles, "
               f"about {check_hours(p, w):.1f} hours in xsim)"
               + ("; no smaller layer checks the same accelerator" if check_hours(p, w) > CHECK_HOURS and less else ""))
