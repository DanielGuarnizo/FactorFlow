"""The row-split pipe family: the hardware FactorFlow can choose from, as a target of design_space.py.

THE HARDWARE. G groups of 16 lanes on the rows, `cols` columns (each of them col_positions columns that share the weights). A group computes one (chunk of 16 channels, tap) pair of
the reduction in each pass, for `cols` output channels at once, and streams the positions of the output, two a cycle. An
activation feeder for each group holds the group's part of the input; weight feeders (p_w of them) bring the weights of
every pass; a drain for each column adds up the groups' sums and accumulates them over the passes; p_out pairs of a merge
and a writer, each for as many columns, bring the results to memory. Every module is its own C program, and FIFOs join them.

THE MAPPING is the hardware's: C, R and S are split over the rows (SARows) and what is left of them is the order of the
passes (ABuf), M over the columns (SACols) and outside everything (DRAM), P and Q are streamed (Acc), Q over the columns too. What is left of M can also be
inside C, R and S: then the sums of all of it wait (Acc), and the chunks of C come from outside, one after the other (DRAM). P can be
cut into tiles outside everything (DRAM): the memories hold the input and the sums of one of them. And several rows of P can be computed at the
same time, each by groups of its own, with the same weights (SARows).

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
                        columns; "1x3x3x2": one chunk, of only 2 channels; "": as many chunks as possible, then R, then S (the position flow only)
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
    tiles               the tiles of P, too, but all in one start: while one is computed the rows come that the next one needs besides, and take the places of
                        those that are over, in a ring. No row is read twice, and no tile waits for the one before
    taps_per_afeed      the taps of the filter (its rows and columns on the rows of the array) that take their pixels from one activation feeder: all of a
                        chunk's, or 1, a feeder for each. The taps need nearly the same pixels at the same time: the rows of the input lie in as many
                        banks as rows of the filter are computed at once, and its columns take one stream, each its own window
    out_rows            the rows of the output that are computed at the same time, each by as many groups as one is: they take the same weights, over the same wires, and an activation feeder
                        gives the pixels of so many rows of the input more, which tap r of row p + n shares with tap r + n of row p
    out_columns         the positions of a row that are computed at the same time, side by side, in the same way: more groups with the same weights. A feeder takes so many pixels of a row
                        as one, and tap s of position q + n has its own among them, or among the next ones. With fewer columns of the filter at a time than it has, a pass turns them
    wide_store          an activation feeder puts away all the pixels that so many ports of its own bring in a cycle, where it else takes them from one port one by one
                        (0): for passes that have used the pixels before they can come one by one. Every row of the input then begins a new memory word
    m_inside            the order of the loops outside P and Q: every pass over the input runs for all the output channels, in blocks of those that the array computes at once, before the
                        next one (True), or all the passes run for one block before the next block (False). Inside, the drains hold the sums of all the blocks and the feeders two chunks
                        of the input; outside, the drains hold the sums of one block and the feeders all the chunks, which every block needs again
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
from targets.rowsplit.bound import FORM as SMALLEST_FORM, no_mapping_beats                 # noqa: F401  (a target gives its bound)
from targets.rowsplit.cost import DEFAULT_BOARD, asked_mhz, core, main_cycles, milliamps, simulated_cycles, tail_and_waits, weight_beat_cycles, whole_device
from targets.rowsplit.hardware import (AFEED_PACK, ADDS_PER_COL, DRAIN_ACC_WORD, FIFO_DEPTH, KNOB_DEFAULTS, LANES, MULS_PER_COL,
                                       OUTPUT_BEAT_POSITIONS, STREAM_LAST_W, afeed_k, afeed_variants, drain_beat, group_dsps, groups_of,
                                       hw_channels, hw_layer, input_pixels, is_chain, is_flow, knob, layer_dims, lean_drain,
                                       link_words, positions, row_gap, rows_split, group_modules, out_cols, column_positions, columns,
                                       drains_of, output_pieces, output_words, shared_ports, simulated, strip, zero_pass, feeders_of, filter_taps, in_rows,
                                       input_row, pass_steps, ring_rows, rows_cut, LEAST_LANES, beats_of, channels, chunk_loops, chunk_of, first_split, groups_a_feeder, packed,
                                       pixel_channels, pixels_a_beat, banks_of, pixels_at_once, ports_a_feeder, sets_of, weighted_groups, feeder_loops, later_pixels, m_blocks, alike, picks, row_steps, windows)

NAME = "row-split-pipe"


# ============================================================================ the space
def divisors(n: int) -> list:
    return [d for d in range(1, n + 1) if n % d == 0]


@functools.lru_cache(maxsize=None)
def shares(C: int, R: int, S: int) -> dict:
    """{groups: [(split, taps_per_afeed, lanes)]}: every way in which so many groups share the reductions of a layer. Any number of chunks can be computed at once. A chunk has more
    than half of the channels of a memory word, or all of the layer's, or it is the only one: two that fit one word are one, with one feeder and groups of twice the lanes. With a
    chunk of a channel the input channels are not computed in parallel at all. The taps computed at once have a feeder each and a group each, or they have one feeder and as few groups as
    hold their products."""
    out = {}
    few = [n for n in range(1, min(C, LANES // 2 + 1)) if C % n == 0]              # no pass has channels of zeros
    for cg, small in [(cg, 0) for cg in range(1, C + 1)] + [(1, n) for n in few]:
        each, chunks = channels(C, cg, small), cg * chunk_loops(C, cg, small)
        if chunks > 1 and not small and (each <= LANES // 2 or each * (chunks - 1) >= C):          # the second: the last one would have no channel
            continue
        for rg, sg in itertools.product(divisors(R), divisors(S)):
            for taps in sorted({1, rg * sg}):
                groups, lanes = packed(taps, each)
                G = cg * rg * sg // taps * groups
                first = not small and G == cg * rg * sg and first_split(C, R, S, G) == (cg, rg, sg)
                out.setdefault(G, []).append(("" if first else f"{cg}x{rg}x{sg}" + f"x{small}" * (small > 0), taps, lanes))
    return out


def params(wl: dict) -> dict:
    """The space for a layer: {parameter: its values}."""
    ways = shares(wl["C"], wl["R"], wl["S"])
    splits, _, lanes = (list(dict.fromkeys(way[i] for G in sorted(ways) for way in ways[G])) for i in range(3))
    ports = BOARDS[DEFAULT_BOARD].fixed_limits["bundles"]
    return {"precision": ["fp32"],
            "groups": sorted(ways), "cols": list(range(1, wl["M"] + 1)),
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
            "m_groups": list(range(1, min(wl["M"], _most_columns(VALUES["fused_lut_lanes"], min(lanes))) + 1)),
            "split": sorted(splits, key=lambda s: tuple(map(int, s.split("x"))) if s else ()), "lanes": sorted(lanes),
            "col_positions": list(VALUES["col_positions"]), "link_registers": [False, True],
            "drains_per_word": list(VALUES["drains_per_word"]), "fused_sum": [False, True],
            "fused_lut_lanes": list(VALUES["fused_lut_lanes"]), "drain_blocks": [False, True],
            "narrow_links": [False, True], "narrow_pixels": [False, True], "shared_ports": [False, True],
            "weights_on_demand": [False, True], "one_state": [False, True], "one_state_ports": [False, True],
            # each number of rows that a strip can have, in as few strips as they need
            **{k: sorted({-(-wl["P"] // rows) for rows in range(1, wl["P"] + 1)}) for k in ("strips", "tiles")},
            "taps_per_afeed": divisors(wl["R"] * wl["S"]),
            "out_rows": list(range(1, min(wl["P"], _most_columns(VALUES["fused_lut_lanes"], min(lanes))) + 1)), "wide_store": list(VALUES["wide_store"]),
            "out_columns": [n for n in VALUES["out_columns"] if n <= wl["Q"]], "m_inside": [False, True],
            "slower": list(range(CLOCK_MAX // CLOCK_STEP))}


VALUES = {"precision": ("fp32",), "pe": ("vendor", "bambu"), "grp_ctrl": ("nested", "nd", "flow"), "reduce": ("drain", "chain"),
          "drain_body": ("shipped", "lean", "flow"), "wline_count": (4, 1), "masters_per_afeed": (1, 2),
          "line": (1, 2, 4, 8, 16, 32), "afeed_memory": ("unaligned", "copies", "parity"), "link_bits": (0, *cost.NARROW_DRAIN_WORD),
          "grp_lut_adders": tuple(range(ADDS_PER_COL + 1)), "p_out": (1, 2, 4, 8), "write_outstanding": (16, 32),
          "unit_cycles": (1, 3, 5), "port_loaders": (False, True), "port_streams": (False, True), "col_positions": (1, 2, 4),
          "link_registers": (False, True), "drains_per_word": (1, 2, 4, 8), "fused_lut_lanes": tuple(range(0, LANES + 1, 8)), "lanes": tuple(range(LEAST_LANES, LANES + 1)), "wide_store": tuple(range(9)), "out_columns": (1, 2, 4, 8),
          **{k: (False, True) for k in ("stream_last", "linear", "grp_coalesce", "grp_fuse_write", "grp_zero_reset", "fused_sum", "drain_blocks", "narrow_links", "narrow_pixels",
                                         "shared_ports", "weights_on_demand", "one_state", "one_state_ports", "m_inside")}}


def legal(p: dict, wl: dict):
    """None if the generator can build point p for this layer, else what stands in the way. Every reason is one of how the
    hardware is made: a design is never refused because of what happened to another."""
    return _form(p, wl) or _length(p, wl)


def _share(p: dict, wl: dict):
    """The rules on how the groups share the reductions, and on how many PEs that makes."""
    G, C, R, S, split, taps, lanes = p["groups"], wl["C"], wl["R"], wl["S"], knob(p, "split"), knob(p, "taps_per_afeed"), knob(p, "lanes")
    ways = shares(C, R, S).get(G, [])
    first = first_split(C, R, S, G) if G > 0 else None
    if (("" if first and split == "x".join(map(str, first)) else split), taps, lanes) not in ways:
        return (f"{G} groups of {lanes} lanes, split {split or 'one after the other'!r}, {taps} taps a feeder: not a way to share {C} channels and {R} x {S} taps"
                + (f"; so many groups have {', '.join(f'{s or first} with {n} lanes and {t} taps a feeder' for s, t, n in ways[:4])}" if ways else ""))
    if split and not is_flow(p):
        return "split: only the position flow's modules are generated for it"
    if not knob(p, "one_state_ports"):
        if taps != 1:
            return f"taps_per_afeed = {taps}: an activation feeder of one state serves one tap of the filter, or all those that are computed at once"
        if lanes != LANES or pixel_channels(p, wl) != LANES:
            return f"{lanes} lanes, C = {C}: only the modules of one state are generated for pixels that don't fill whole 512-bit words"
    if knob(p, "out_columns") > 1 and taps == 1 and (sg := rows_split((0, C, 0, 0, R, S), G, split)[2]) > 1:
        return f"out_columns: a feeder gives each position the pixels of all the {sg} columns of the filter that are computed at once, which begin with the same one of a wide pixel"
    if knob(p, "fused_lut_lanes") >= lanes + 8:
        return f"fused_lut_lanes = {knob(p, 'fused_lut_lanes')}: {knob(p, 'fused_lut_lanes') - 8} are all the {lanes} lanes already"
    units, wide = group_modules(p), columns(p)
    if units * (group_dsps(p) if knob(p, "fused_sum") else wide * MULS_PER_COL * 2) > BOARDS[DEFAULT_BOARD].device["dsp"]:
        return f"{units} x {wide} columns: more multipliers than the chip has DSPs for"
    return None


def _form(p: dict, wl: dict):
    """The rules that don't look at how many positions a pass has."""
    if min(p["groups"], p["cols"], knob(p, "m_groups"), knob(p, "out_rows"), knob(p, "out_columns")) < 1:
        return "an array has groups, sets of them and columns"
    return _parts(p, wl) or _share(p, wl)


def _parts(p: dict, wl: dict):
    """Those of them that are not about the groups' share of the reductions."""
    for k, values in VALUES.items():
        if p.get(k, KNOB_DEFAULTS.get(k)) not in values:
            return f"{k} = {p.get(k)!r}: the generator knows {list(values)}"
    for k in ("N", "Pstride", "Qstride", "Rdilation", "Sdilation"):
        if wl.get(k, 1) != 1:
            return f"{k} = {wl[k]}: the generator's loops know no batch, stride or dilation"
    G, cols, W, flow, lin = p["groups"], p["cols"], p["block_W"], is_flow(p), knob(p, "linear")
    K, N, wide = sets_of(p), knob(p, "col_positions"), columns(p)
    body, lb, stream = knob(p, "drain_body"), knob(p, "link_bits"), p["stream_last"]
    if (K != 1 or N != 1) and not flow:
        return "m_groups, out_rows, out_columns, col_positions: only the position flow's modules are generated for them"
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
    if knob(p, "out_rows") > 1 and not knob(p, "one_state_ports"):
        return "out_rows: an activation feeder of one state gives the pixels of several rows of the output"
    if knob(p, "out_columns") > 1 and not knob(p, "one_state_ports"):
        return "out_columns: an activation feeder of one state gives the pixels of several positions side by side"
    if knob(p, "drains_per_word") > 1 and not flow:
        return "drains_per_word: only the flow's drains write a part of a memory word"
    if K > 1 and N > 1:
        return "m_groups and col_positions: no activation feeder is generated for several sets of groups and words of more pairs"
    if knob(p, "slower") and not 0 < knob(p, "slower") < asked_mhz({**p, "slower": 0}, strip(p, wl)) / CLOCK_STEP:
        return f"slower = {p['slower']}: the card has no clock so many steps of {CLOCK_STEP} MHz below the one the kernel can reach"
    if wide * K % knob(p, "p_out"):
        return f"{p['p_out']} output ports do not divide the {wide * K} columns: every port writes as many"
    if p["p_w"] < 1 or weighted_groups(p) % p["p_w"]:
        return f"{p['p_w']} weight feeders do not divide the {weighted_groups(p)} groups with weights of their own: every feeder feeds as many"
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
    """The rules on how many positions a pass of the position flow has, and so on the strips of rows, and on how many pixels come at once: those about CUTS."""
    n, cols, G, one, tiles = rows_cut(p), p["cols"], p["groups"], knob(p, "one_state"), knob(p, "tiles")
    if n < 1 or (n - 1) * strip(p, wl)["P"] >= wl["P"]:
        return f"{n} strips of rows: the last one would have none of the {wl['P']} rows"
    if knob(p, "out_rows") > wl["P"]:
        return f"{p['out_rows']} rows of the output at the same time: it has {wl['P']}"
    if (N := knob(p, "out_columns")) > wl["Q"]:
        return f"{N} positions side by side at the same time: a row has {wl['Q']}"
    if N > 1 and (knob(p, "wide_store") == 0 or pixels_at_once(p, wl) % N):
        return f"out_columns: a feeder reads the pixels of {N} positions as one word, which comes from its ports whole"
    if n > 1 and not knob(p, "one_state_ports"):
        return "strips, tiles: what they make smaller are the memories beside a feeder and a drain of one state; Bambu makes the others itself"
    if knob(p, "wide_store") and not knob(p, "one_state_ports"):
        return "wide_store: an activation feeder of one state puts several pixels away in a cycle"
    if knob(p, "m_inside") and not knob(p, "one_state_ports"):
        return "m_inside: a drain keeps the sums of all the blocks of output channels in the memory beside it, which those of one state have"
    if knob(p, "m_inside") and m_blocks(p, wl) == 1:
        return "m_inside: one block of output channels is inside the reductions and outside them"
    if knob(p, "wide_store") == pixels_a_beat(p, wl) == 1:
        return "wide_store = 1: a memory word has one pixel, and an activation feeder puts one away in a cycle anyway"
    if tiles > 1 and knob(p, "strips") > 1:
        return "tiles and strips: a start has all the tiles"
    if feeder_loops(p, wl)[0] > 1 and shared_ports(p) and weighted_groups(p) // p["p_w"] * cols < 3:          # of pixels: tiles of P, or the chunks of C outside the blocks of M
        return f"tiles or m_inside, and a pass of {weighted_groups(p) // p['p_w'] * cols} beats of weights: what comes behind them over the same port is known three cycles after they begin"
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
        if in_rows(p) and _too_short(p, strip(p, wl)):
            return f"{n_pos} positions a pass, {wl['Q']} in a row: a feeder with its rows in banks knows a few cycles after a pass or a row begins where the next one starts"
        return None
    if n_pos < OUTPUT_BEAT_POSITIONS // 2:
        return f"{n_pos} positions a pass: the flow's drain writes a pass's last output beat during the next one, which must be long enough"
    if groups_of(layer_dims(wl), G, knob(p, "split"))[1] == 1:
        return "one pass a group: the flow's drain counts the words that fill the pipelines as a first pass, and would write them out"
    if knob(p, "drain_blocks") and F_.held_sums(n_pos, knob(p, "fused_sum")) < 2:
        return f"{n_pos} positions a pass: too few to wait in a FIFO between two passes"
    if cols >= n_pos // 2:
        return f"{cols} columns: the flow brings one column's weights with each of the {n_pos // 2} position pairs of a pass"
    return None


def _too_short(p: dict, wl: dict) -> bool:
    """Whether a pass, a row of it or one of the input is over before a feeder with its rows in banks knows what follows (src/generator/rows_feeder.py)."""
    banks, at_once, (_, _, nch, (_, rg, _)) = banks_of(p, wl), pixels_at_once(p, wl), groups_of(layer_dims(wl), p["groups"], knob(p, "split"))
    turns = any(r % banks for r in range(0, wl["R"], rg if knob(p, "taps_per_afeed") > 1 else 1))          # a pass can begin in another bank than the first
    words = input_row(p, wl) // at_once + 2 * (picks(p, wl) > 1) - (knob(p, "tiles") > 1 and nch > 1)
    return pass_steps(p, wl) <= F_.ROWS_AHEAD + turns or min(row_steps(p, wl) + windows(p, wl) - 1, words) <= 3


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
             ("strips", f"st{knob(p, 'strips')}"), ("tiles", f"ti{knob(p, 'tiles')}"), ("taps_per_afeed", f"ta{knob(p, 'taps_per_afeed')}"), ("lanes", f"ln{knob(p, 'lanes')}"),
             ("out_rows", f"or{knob(p, 'out_rows')}"), ("wide_store", f"ws{knob(p, 'wide_store')}"), ("m_inside", "mi"), ("out_columns", f"oc{knob(p, 'out_columns')}"), ("slower", f"sl{knob(p, 'slower')}"))
    return "/".join([f"{p['groups']}g{p['cols']}c", f"W{p['block_W']}", f"l{p['line']}", f"lw{p['wline']}", f"m{p['masters_per_afeed']}",
                     f"pw{p['p_w']}", "stream" if p["stream_last"] else "dump", p["pe"]]
                    + [text for k, text in flags if knob(p, k) != KNOB_DEFAULTS[k] and not (is_flow(p) and k == "drain_body")])


# ============================================================================ every point of the space
# A STRUCTURE is a value of every parameter except these, which size a feeder or pick an adder. legal() treats these one
# by one (wline and wline_count together, line and afeed_memory too), so a structure is legal if it is with the values below, and then so is each
# legal value of its own.
ARRAY = ("groups", "cols", "m_groups", "col_positions", "out_rows", "out_columns")
SIZING = {"line": 1, "afeed_memory": "unaligned", "wline": 1, "wline_count": 4, "masters_per_afeed": 1, "p_w": 1, "grp_lut_adders": 0,
          "fused_lut_lanes": 0, "drain_blocks": False, "narrow_links": False, "narrow_pixels": False, "shared_ports": False, "slower": 0}


# the position flow is one form (legal()), and only it has these: elsewhere they keep their defaults
FLOW_FORM = {"grp_ctrl": "flow", "block_W": 2, "drain_body": "flow", "linear": True, "stream_last": True, "link_bits": 0,
             "reduce": "drain", "grp_fuse_write": False}
FLOW_ONLY = ("m_groups", "split", "col_positions", "unit_cycles", "port_loaders", "port_streams", "drains_per_word", "fused_sum",
             "weights_on_demand", "one_state", "one_state_ports", "strips", "tiles", "taps_per_afeed", "lanes", "out_rows", "out_columns", "wide_store", "m_inside")
# how the groups share the reductions: shares() has the values that go together, and _share() the rules about them
SHARE = ("split", "taps_per_afeed", "lanes")
# these ask for nothing at the value here: structures() tries their others last, one parameter after the other
STEPS = {"p_out": 1, "link_registers": False, "drains_per_word": 1}
# these say in how many parts the array computes the layer and in which order, and how fast its feeders take the pixels in: the structures that differ only in them are a family (families())
CUTS = ("strips", "tiles", "wide_store", "m_inside")
# what the rules about these (_length()) read of a structure besides
LENGTH = ("groups", "cols", "block_W", "grp_ctrl", "linear", "split", "taps_per_afeed", "col_positions", "drains_per_word", "one_state", "one_state_ports", "out_rows", "out_columns", "m_groups")


def _most_columns(lut_lanes, lanes: int) -> int:
    """The columns of so many lanes the chip has DSPs for: two a product, or for a fused sum with so many lanes of LUTs those of a pair of columns."""
    least = 2 * lanes if lut_lanes is None else group_dsps({"cols": 2, "fused_lut_lanes": max(lut_lanes), "lanes": lanes}) / 2
    return int(BOARDS[DEFAULT_BOARD].device["dsp"] // least)


def arrays(space: dict, wl: dict) -> list:
    """The array sizes of the space, [{parameter of ARRAY: value}]: those whose multipliers the chip has DSPs for, without sets
    whose every column has one output channel less to compute than it could (with M / m_groups columns they are as fast)."""
    fused, ways = space.get("fused_lut_lanes", [0]) if any(space.get("fused_sum", [False])) else None, _ways(space, wl)
    most = {G: _most_columns(fused, min(lanes for _, _, lanes in ways[G])) for G in space["groups"] if ways.get(G)}
    G, cols, K, N, rows, beside = (space.get(n, [1]) for n in ARRAY)
    return [dict(zip(ARRAY, (g, c, k, n, r, b))) for g in G for c in cols if g * c <= most.get(g, 0) for k in K if g * c * k <= most[g] and (k == 1 or c <= -(-wl["M"] // k))
            for n in N if n == 1 or k == 1 for r in rows if (n == 1 or r == 1) and g * c * k * n * r <= most[g] for b in beside if (n == 1 or b == 1) and g * c * k * n * r * b <= most[g]]


def _ways(space: dict, wl: dict) -> dict:
    """shares(), those of the space."""
    return {G: [way for way in ways if all(v in space.get(n, [KNOB_DEFAULTS[n]]) for n, v in zip(SHARE, way))] for G, ways in shares(wl["C"], wl["R"], wl["S"]).items()}


def _forms(part: dict, size: dict, names: list, wl: dict) -> list:
    """The choices of the parameters `names` that pass _form() for an array size, in the order of itertools.product(). Those of STEPS come one after the other, each with the
    choices that are legal so far: at the value it has before, none of them stands in the way of another parameter. Those of SHARE come between, together: no other rule is about them."""
    steps = {n: v for n, v in STEPS.items() if n in names}
    values = {n: [size[n]] if n in size else part[n] for n in names}
    if any(size[n] not in part[n] for n in size if n in names):
        return []
    ways = [{n: v for n, v in zip(SHARE, way) if n in names} for way in _ways(part, wl).get(size["groups"], [])]
    before = {**steps, **{n: KNOB_DEFAULTS[n] for n in SHARE if n in names}}
    legal = [q for q in (dict(zip(names, v)) for v in itertools.product(*([before[n]] if n in before else values[n] for n in names))) if _parts({**q, **SIZING}, wl) is None]
    legal = [q for q in ({**q, **way} for q in legal for way in ways) if _share({**q, **SIZING}, wl) is None]
    for n, first in steps.items():
        legal = [q for q in ({**q, n: v} for q in legal for v in values[n]) if q[n] == first or _parts({**q, **SIZING}, wl) is None]
    place = {n: {v: i for i, v in enumerate(values[n])} for n in names}
    return sorted(legal, key=lambda q: [place[n][q[n]] for n in names])


def families(space: dict, wl: dict):
    """The legal structures (every parameter that is not in SIZING) in families: (the parameters that are not in CUTS, [the legal values of those that are]).
    A split that is the one of "" has no other name (shares())."""
    names = [n for n in space if n not in SIZING and n not in CUTS]
    cuts = [dict(zip(CUTS, v)) for v in itertools.product(*(space[n] for n in CUTS)) if 1 in v[:2]]
    flow = {**space, **{n: [v for v in space[n] if v == x] for n, x in FLOW_FORM.items()}}
    blocks = {**space, "grp_ctrl": [v for v in space["grp_ctrl"] if v != "flow"],
              **{n: [v for v in space[n] if v == KNOB_DEFAULTS[n]] for n in FLOW_ONLY}}
    legal = functools.lru_cache(maxsize=None)(lambda read: [c for c in cuts if _length({**dict(zip(LENGTH, read)), **c, **SIZING}, wl) is None])
    for size in arrays(space, wl):
        for part in (flow, blocks):
            for q in _forms(part, size, names, wl):
                if some := legal(tuple(knob(q, n) if n in KNOB_DEFAULTS else q[n] for n in LENGTH)):
                    yield q, some


def structures(space: dict, wl: dict):
    """The legal structures, one after the other."""
    return ({**q, **cut} for q, cuts in families(space, wl) for cut in cuts)


_GROUP = {}                    # the sizes of the groups of the structures seen so far


def _groups(q: dict, space: dict) -> set:
    """The sizes (cost.group_size()) of a group of structure q with each choice of the units that are built of LUTs."""
    adders, lanes = tuple(space["grp_lut_adders"]), tuple(space["fused_lut_lanes"])
    k = (adders, lanes, *(v for n, v in q.items() if n not in STEPS and n not in CUTS and n not in ("groups", "m_groups", "split", "taps_per_afeed", "out_rows", "out_columns")))
    if k not in _GROUP:
        _GROUP[k] = {cost.group_size({**q, **SIZING, "grp_lut_adders": a, "fused_lut_lanes": b}) for a in adders for b in lanes}
    return _GROUP[k]


def _with_groups(around: dict, q: dict, space: dict) -> list:
    """The resources of a structure for each size that its groups can have, from those of what is around them: rounded down, because cost.resources() rounds."""
    n = group_modules(q)
    return [{r: math.floor(v) for r, v in {**around, "lut": around["lut"] + (1 - cost.PAIRED_LUT) * n * lut, "dsp": around["dsp"] + n * dsp, "ff": around["ff"] + n * ff}.items()}
            for lut, dsp, _, ff in _groups(q, space)]


def least(family: tuple, space: dict, wl: dict, bd):
    """What no design of a family beats, closer and closer: lists of [(ms, resources)], one for all its structures or one for each. A design is as slow as one of the pairs or
    slower, and takes no less.
      1. A column takes a cycle for each position of the layer, at the clock that no floorplan and no memory exceeds, and around the groups of PEs there is only the shell, with
         a port for each activation feeder and writer.
    And where groups, drains and feeders have one state:
      2. with the modules around them too, each as small as in any of the structures, and on the fewest ports that can bring all there is;
      3. each structure with its own modules, in the time that the law of cycles gives to a design whose every group has a memory port for its weights. (Weights that come more
         slowly, but not so that the passes wait for them, leave the outputs more time: as slow as that they are the best.)"""
    q, cuts = family
    one = {**q, **cuts[0]}
    passes = groups_of(layer_dims(wl), q["groups"], knob(q, "split"))[1]
    cycles = hw_channels(wl["M"], out_cols(q)) // out_cols(q) * passes * -(-wl["P"] // knob(q, "out_rows")) * -(-wl["Q"] // knob(q, "out_columns")) / knob(q, "col_positions")
    ms, ports = cycles / (asked_mhz({**one, **SIZING}, strip(one, wl), smaller=True) * 1e3) + cost.HOST_START_US * 1e-3, feeders_of(q) + knob(q, "p_out")
    around = {"lut": (1 - cost.PAIRED_LUT) * (cost.platform_lut(ports) + cost.TOP_LUT + cost.TOP_LUT_PER_PORT * ports), "dsp": bd.shell["dsp"],
              "ff": cost.TOP_FF + cost.PLATFORM_FF + cost.PLATFORM_FF_PER_PORT * ports}
    yield [[(ms, needs) for needs in _with_groups(around, q, space)]]
    if not knob(q, "one_state_ports"):
        return
    sizes = [{**q, **cut, **SIZING, "shared_ports": True} for cut in cuts]
    # With stores of one width only whether there are tiles changes the logic, and the memories shrink with each cut: one design of each kind, the most cut, says it for all.
    # The logic grows with the width, not to speak of stores that put the pixels of a word away one by one
    kinds = {(p["wide_store"], p["tiles"] > 1, knob(p, "m_inside")): p for p in sorted(sizes, key=rows_cut)}
    narrow = sorted({width for width, *_ in kinds})[:2]
    logic = _smallest([x for (width, *_), p in kinds.items() if width in narrow for x in _around(p, wl, bd)])
    memory = min(cost.feeder_size(p, strip(p, wl), feeder_loops(p, strip(p, wl))[2])[2] for p in kinds.values())
    yield [[(ms, needs) for needs in _with_groups({**logic, "bram": bd.shell["bram"] + feeders_of(q) * memory}, q, space)]]
    out = []
    for p in sizes:
        part, mhz = strip(p, wl), asked_mhz(p, strip(p, wl))
        if mhz <= 0:                   # memories so large that no clock is slow enough for them
            out.append([(math.inf, around)])
            continue
        fast = {**p, "shared_ports": False, "p_w": weighted_groups(p), "masters_per_afeed": max(space["masters_per_afeed"])}

        def time_at(clock):
            c = core(fast, part, clock)
            in_time = c["n_comp"] + min(c["n_load"], c["prefetch"]) - c["last_pass"]
            n, waits = tail_and_waits(fast, part, {**c, "n_w_own": max(c["n_w_own"], in_time)})
            return (c["n_main"] + n) / clock, waits
        ms = knob(p, "strips") * (float(cost.at_best(time_at, mhz)) + cost.start_us(p)) * 1e-3
        out.append([(ms, needs) for needs in _with_groups(_smallest(_around(p, wl, bd)), q, space)])
    yield out


def least_of_size(size: dict, space: dict, wl: dict, bd) -> list:
    """[(ms, resources)]: the same for an array size, from the first of these lists: for each way to share the reductions, that of the form whose groups are the smallest and
    the fastest."""
    return [x for way in _ways(space, wl)[size["groups"]]
            for x in next(least(({**KNOB_DEFAULTS, **SMALLEST_FORM, **size, **dict(zip(SHARE, way))}, [{**dict.fromkeys(CUTS, 1), "m_inside": False}]), space, wl, bd))[0]]


def _around(p: dict, wl: dict, bd) -> list:
    """What point p takes but for its groups of PEs, with wide links and with narrow ones."""
    part = strip(p, wl)
    size, out = {**cost.module_sizes(p, part), "grp": (0, 0, 0, 0)}, []
    for x in (p, {**p, "narrow_links": True}):
        lighter = dict(zip(("lut", "ff"), cost.lighter_weight_links(x, part)))
        out.append({r: v - lighter.get(r, 0) for r, v in whole_device(x, part, bd, size).items() if r != "milliamps"})
    return out


def _smallest(needs: list) -> dict:
    return {r: min(x[r] for x in needs) for r in needs[0]}


_AXES = {}                     # of the structures seen so far: many have the same


def axes_of(q: dict, space: dict, wl: dict) -> list:
    """The legal values of structure q on each sizing axis, as the parameters they set; the weight feeders are one axis. Where pixels come between
    their weights, the time that these take depends on whether links are narrow, too. No rule is about one of them and one of STEPS, or the split."""
    k = (*(v for n, v in q.items() if n not in STEPS and n != "split"), *wl.values(), *(tuple(space[n]) for n in SIZING))
    if k not in _AXES:
        _AXES[k] = _axes(q, space, wl)
    return _AXES[k]


def _axes(q: dict, space: dict, wl: dict) -> list:
    def values(*names):
        every = (dict(zip(names, v)) for v in itertools.product(*(space[n] for n in names)))
        return [kw for kw in every if legal({**q, **SIZING, **kw}, wl) is None]
    narrow = ["narrow_links"]
    feeders, others = (narrow, []) if knob(q, "one_state_ports") else ([], narrow)
    weights = [{**a, **b} for a, b in itertools.product(values("wline", "wline_count"), values("p_w", "shared_ports", *feeders))]
    lines = values("line", "afeed_memory")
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
    design takes at best, and .wires is a share of the wires that every floorplan takes, and wires_at() a closer one: the search builds
    the points that are good enough, and build() knows their floorplan."""
    common = {}                # what an axis adds is the same for many structures: computed once for each set of what it depends on

    def __init__(self, q: dict, space: dict, wl: dict, bd):
        import numpy as np
        axes = axes_of(q, space, wl)
        rows, self.part = wl["P"], strip(q, wl)
        wl, (lines, masters, weights, _) = self.part, axes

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
        ports = (knob(q, "port_loaders"), knob(q, "port_streams"), knob(q, "link_registers"), knob(q, "one_state"),
                 knob(q, "one_state_ports") and (q["split"], knob(q, "taps_per_afeed"), knob(q, "lanes"), knob(q, "tiles"), knob(q, "wide_store"), knob(q, "m_inside")))
        written = knob(q, "one_state_ports") and (knob(q, "p_out"), knob(q, "drains_per_word"))         # there narrow links, and so what the outputs go in, are on this axis
        read = is_flow(q), knob(q, "linear"), positions(q, wl), q["split"]
        weight_side = once("weights", lambda: extra(weights), ports, written)
        shared = once("shared", sharing, ports) + np.zeros((len(masters), len(weights), len(base)))
        input_side = once("input", lambda: np.array([extra({**v, **m} for m in masters) for v in lines]), ports, *read)      # every port has a cache of a line
        last = once("adders", lambda: extra(axes[3]), q["pe"], q["block_W"], q["link_bits"], knob(q, "weights_on_demand"), q["grp_ctrl"], q["reduce"], q["unit_cycles"], knob(q, "fused_sum"), ports,
                    knob(q, "p_out"), knob(q, "drains_per_word"))
        self.resources = {r: v + input_side[:, :, k, None, None] + weight_side[:, k, None] + last[:, k] + shared[None, :, :, None, k]
                          for k, (r, v) in enumerate(base.items())}
        wiring = [self.resources.pop(r) for r in base if isinstance(r, int)]
        self.wires = floorplan.least_wires(*wiring, larger=np.maximum)

        # the clocks: a slower one only saves current (cost.at_best()). Where that isn't the largest share, a step more only costs time. (What more strips save may be the largest here)
        others = [v for r, v in shares_of(self.resources, bd).items() if r not in ("milliamps", "bram")]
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

        def times(mhz):            # of every design at this clock, and whether any waits for the ports that write
            own, prefetch, late, tiles, last, first = once("weights' time", lambda: np.array([[c["n_w_own"], c["prefetch"], c["late"], c["late_tiles"], c["last_pass"], cost.first_weights(at(v), c)]
                                                                                              for v in weights for c in (core(at(v), wl, mhz),)]).T, mhz, ports, written, knob(q, "weights_on_demand"))
            load = once("input's time", lambda: np.array([[c["n_load"] - c["late"] for m in masters for c in (core(at(v, m), wl, mhz),)] for v in lines]),
                        mhz, ports, *read)
            c = core(at(), wl, mhz)
            start = np.array([[cost.start_us(at(m, v)) * mhz for v in weights] for m in masters])
            main = main_cycles(c["n_comp"], load[..., None] + late, own, prefetch, last, np.maximum)[1]
            end, waits = np.array([tail_and_waits(at(), wl, {**c, "n_w_own": x, "late_tiles": y}) for x, y in zip(own.tolist(), tiles.tolist())]).T
            return (knob(q, "strips") * (main + first + start + end) / (mhz * 1e3))[..., None], waits.any()
        times = functools.lru_cache(None)(times)
        self.time_ms = np.stack([cost.at_best(times, asked_mhz(at(v), wl)) for v in slower])

    def point(self, i: int) -> dict:
        """The point at flat index i of the arrays."""
        p = dict(self.q)
        for axis in reversed(self.axes):
            i, j = divmod(int(i), len(axis))
            p.update(axis[j])
        return {n: p[n] for n in self.space}

    def wires_at(self, i: int) -> float:
        """The share of the wires that every floorplan of the point at index i takes, from how many of its groups each region can have: infinite if it fits nowhere."""
        return floorplan.no_floorplan_beats(self.point(i), self.part)


def grid(q: dict, space: dict, wl: dict, bd) -> Grid:
    return Grid(q, space, wl, bd)


# ============================================================================ a point as FactorFlow's architecture
def mapped_layer(p: dict, wl: dict) -> dict:
    """The layer FactorFlow maps: the output channels in whole groups of cols, as the hardware runs them, the input channels in whole chunks, a row of the
    output in whole groups of col_positions, and the rows in whole strips."""
    N, cg = knob(p, "col_positions") * knob(p, "out_columns"), rows_split(layer_dims(wl), p["groups"], knob(p, "split"))[0]
    return dict(wl, M=hw_channels(wl["M"], out_cols(p)), C=pixel_channels(p, wl) * cg * chunk_loops(wl["C"], cg, chunk_of(knob(p, "split"))), P=rows_cut(p) * strip(p, wl)["P"], Q=-(-wl["Q"] // N) * N)


def split_of(p: dict, wl: dict) -> dict:
    """{level: {dimension: factor}} of the mapping the hardware runs, the loops of a level outermost first. The Q on the
    columns counts pairs of positions: a column computes the two positions of a pair one after the other, and every N-th
    pair of the sequence. (Where a pass isn't whole words of N pairs, the sequence of the hardware is shorter than whole rows of Q
    rounded up to N, and the cycles of an iteration are the smaller for it.)"""
    M, C, P, Q, R, S = layer_dims(mapped_layer(p, wl))
    cg, rg, sg = rows_split(layer_dims(wl), p["groups"], knob(p, "split"))
    N, n, rows, beside = knob(p, "col_positions"), rows_cut(p), knob(p, "out_rows"), knob(p, "out_columns")
    at_once = pixel_channels(p, wl) * cg
    # the order: the blocks of output channels outside the reductions, or inside them, where the sums of all of them wait in the drains. Then the chunks of input channels
    # are the outermost loop, which leaves a chunk in the feeders at a time, unless these keep the rows that the next tile needs of every chunk
    blocks, chunks, parts = {"M": M // out_cols(p)}, {"C": C // at_once}, {"P": n} if n > 1 else {}
    inside = knob(p, "m_inside")
    return {"DRAM": {**parts, **(({} if knob(p, "tiles") > 1 else chunks) if inside else blocks)}, "ABuf": {**({} if inside and knob(p, "tiles") == 1 else chunks), "R": R // rg, "S": S // sg},
            "Acc": {**(blocks if inside else {}), "P": P // (n * rows), "Q": Q // (N * beside)}, "SACols": {"M": p["cols"], **({"Q": N} if N > 1 else {})},
            "SARows": {"C": at_once, "R": rg, "S": sg, "M": knob(p, "m_groups"), **({"P": rows} if rows > 1 else {}), **({"Q": beside} if beside > 1 else {})}}


def resources(p: dict, wl: dict, bd=None) -> dict:
    """What point p needs of the board (cost.resources())."""
    return cost.resources(p, strip(p, wl), bd)


def build(p: dict, wl: dict, bd):
    """Point p as a FactorFlow architecture, with the clock of its floorplan. The loops are pinned: they are the hardware."""
    from arch import Arch
    from computations import conv_coupling_with_stride_and_batches as coupling
    from levels import ComputeLevel, FanoutLevel, MemLevel

    split, layer, need = split_of(p, wl), mapped_layer(p, wl), resources(p, wl, bd)
    n, wl = knob(p, "strips"), strip(p, wl)         # every start loads its input, runs its passes and writes its outputs
    fp = floorplan.place(p, wl)
    mhz = asked_mhz(p, wl, fp)
    c, G, cols = core(p, wl, mhz), p["groups"], columns(p)
    dims = coupling.dims

    # the products of a beat of weights: those of a group's lanes, on average over the groups where some have lanes to spare
    lanes, per_beat = math.prod(split["SARows"].values()) / group_modules(p), weight_beat_cycles(p, 0.0, c["port_cycles"])
    # FactorFlow keeps the weights that are the same from one tile to the next, if one pass takes them all. The groups get them again
    again = rows_cut(p) - 1 if n * c["n_pass"] == rows_cut(p) else 0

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
         "ports": feeders_of(p) * ports_a_feeder(p), "rounds": n * c["load_rounds"], "extra_latency": c["round_cycles"] + c["late"], "stalls_consumer": True},
        # the weights come during the passes, ahead of them by at most their FIFOs, or behind the pixels of the same port
        {"name": "weights", "operands": ["w"], "bandwidth": p["p_w"] * lanes / per_beat,
         "words_per_txn": lanes * p["wline"], "ports": p["p_w"], "extra_latency": 0.0 if knob(p, "port_streams") else c["tm"], "stalls_consumer": False,
         "after_last": n * c["last_pass"],
         "buffer_words": n * c["prefetch"] * p["p_w"] * lanes / per_beat if knob(p, "one_state_ports") else
                         0 if shared_ports(p) else weighted_groups(p) * FIFO_DEPTH * lanes,
         # a pass of zeros at the end, and the pixels that come between the weights
         "extra_words": lanes * ((n * zero_pass(p) + again) * weighted_groups(p) * p["cols"] + n * cost.pixels_between(p, wl, c["port_cycles"]) * p["p_w"] / per_beat)}]
    pixels = (wl["P"] + wl["R"] - 1) * (layer["Q"] + wl["S"] - 1)
    rows = {d: f for d, f in split["SARows"].items() if d == "C" or f > 1}
    levels = [dram,
              memory("ABuf", layer["C"] * pixels, 1e9, ("in",), multiple_buffering=1),
              memory("Acc", drains_of(p) * max(c["n_kept"], math.prod(split["Acc"].values())), 2.0 * drains_of(p), ("out",), multiple_buffering=1),
              FanoutLevel(name="SACols", mesh=cols, dims=list(split["SACols"]), factors_constraints=split["SACols"]),
              FanoutLevel(name="SARows", mesh=knob(p, "lanes") * group_modules(p), dims=list(rows), factors_constraints=rows),
              *(memory(n, 1, 2.0, (x,)) for n, x in (("InRegister", "in"), ("WRegister", "w"), ("OutRegister", "out"))),
              ComputeLevel(name="Compute", mesh=1, compute_energy=1.0, cycles=c["pass_t"] * c["n_kept"] / c["n_col"] / math.prod(split["Acc"].values()))]
    a = Arch(levels, coupling=coupling, name=key(p))
    a.resources, a.clock_mhz, a.fixed_cycles = need, mhz, n * (cost.outputs(p, wl, c, mhz) + c["t_rt"])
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
    K, N, taps, tiles, rows = knob(p, "m_groups"), knob(p, "col_positions"), knob(p, "taps_per_afeed"), knob(p, "tiles"), knob(p, "out_rows")
    cg, rg, sg = c["split"]
    bits, words = link_words(p)
    la, one, lanes, each, own = knob(p, "grp_lut_adders"), knob(p, "one_state"), knob(p, "lanes"), pixel_channels(p, wl), groups_a_feeder(p)
    grid = "x".join(map(str, hw_layer(wl["P"], wl["Q"])))
    route, layer_channels = floorplan.routing_of(fp), each * cg * c["nch"]
    return [
        ("array", f"{lanes * G} rows x {cols} columns = {lanes * G * cols} multiply-accumulate units"),
        ("rows", f"the reductions: {G} groups of {lanes} lanes, C {each * cg} x R {rg} x S {sg}" + (f"; {own} groups have the {taps * each} products of {taps} taps" if own != taps else "")
                 + (f", {lanes * own - taps * each} to spare" if lanes * own > taps * each else "") + (f"; {layer_channels} channels for the layer's {wl['C']}" if layer_channels > wl["C"] else "")),
        ("columns", f"the outputs: M {out_cols(p)}" + (f", in {K} sets of groups with {p['cols']} columns each" if K > 1 else "")
                    + (f" x {N} pairs of positions, which share the weights" if N > 1 else "") + (f", for each of {rows} rows at the same time, which share the weights" if rows > 1 else "")
                    + (f", and for each of {knob(p, 'out_columns')} positions side by side, which share them too" if knob(p, "out_columns") > 1 else "") + f"; P and Q are streamed, {c['n_pos']} positions a pass "
                    + ("(linear)" if knob(p, "linear") else f"(a {grid} grid)")),
        ("schedule", (f"{tiles} tiles of {wl['P']} rows x " if tiles > 1 else "") + (f"{c['ppg']} (chunk, tap) pairs x {m_blocks(p, wl)} times the array's output channels" if knob(p, "m_inside") else f"{c['n_mb'] // tiles} times the array's output channels x {c['ppg']} (chunk, tap) pairs")
                     + f" = {c['n_pass']} passes of {c['pass_t']:.0f} cycles" + (f", in each of {n} strips of {wl['P']} rows" if n > 1 else "")),
        ("compute groups", {"nd": "one loop", "nested": "a loop for each block", "flow": "position flow"}[knob(p, "grp_ctrl")]
                           + (" in a loop of one state, a word and a position a cycle" if one else (", one word a position pair" if N == 1 else f", one word for {N} position pairs") if is_flow(p) else f", blocks of {W} positions")),
        ("reduction", "a chain of groups" if is_chain(p) else "the drains add the groups' partial sums"),
        ("group to drain links", f"{bits} bits, {words} word(s) a block"),
        ("drains", ("a loop of one state, " if one else f"{knob(p, 'drain_body')} body, ") + ("one sum of all the groups" if knob(p, "fused_sum") else f"{c['drain_adders']} adders each") + ", outputs written "
                   + ("during the last pass" if p["stream_last"] else "after the last pass")),
        ("activation feeders", f"{feeders_of(p)}, each {f'for {taps} taps of the filter, ' if taps > 1 else ''}{f'for {K} groups, ' if K > 1 else ''}{f'for {rows} rows of the output, ' if rows > 1 else ''}{ports_a_feeder(p)} memory port(s) of 512 bits, requests of {p['line']} beat(s), "
                               f"{feeder_loops(p, wl)[2]} chunk(s) of {each} channels buffered" + " and the next one" * (knob(p, "m_inside") and tiles == 1 and c["nch"] > 1) + (f", {pixels_a_beat(p, wl)} pixels a beat" if pixels_a_beat(p, wl) > 1 else "")
                               + (f", {pixels_at_once(p, wl)} put away in a cycle" if pixels_at_once(p, wl) > 1 else "")),
        ("weight feeders", f"{p['p_w']}, requests of {p['wline']} beat(s)"
                           + (f", {knob(p, 'wline_count')} request(s) cached" if p["wline"] > 1 else "")),
        ("PEs", f"the products of a pass added in one operation that rounds once; {min(knob(p, 'fused_lut_lanes'), lanes)} of a column's {lanes} without a shared DSP"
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
    return all_cycles(p, wl) * knob(p, "lanes") * group_modules(p) * columns(p) / XSIM_MAC_CYCLES_PER_S / 3600


def build_shape(p: dict, wl: dict) -> tuple:
    """What point p's modules are for this layer beyond p itself: the values that size hardware or select a branch of a
    generator, with every loop count that only repeats reduced to "once" or "more than once"."""
    wl = strip(p, wl)                                # how many there are, and what the last one lacks, only the host knows
    c = core(p, wl, 100)
    def many(n): return min(n, 2)
    cols, masters = out_cols(p), ports_a_feeder(p)
    tables, _ = afeed_variants(groups_of(layer_dims(wl), p["groups"], knob(p, "split"))[0])
    regular = [t == [[k, r, s] for k in range(c["nch"]) for r in range(wl["R"]) for s in range(wl["S"])] for t in tables]
    raw, out = c["nch"] * beats_of(p, wl, input_pixels(p, wl)), c["n_mb"] * knob(p, "p_out") * math.prod(output_words(p, c["n_kept"])[1:])
    return (c["split"], c["afeed_k"], c["drain_adders"], many(c["n_mb"]), many(c["ppg"]), many(c["nch"]), many(m_blocks(p, wl)), many(c["blocks"]),
            many(c["out_beats"]), hw_channels(wl["M"], cols) - wl["M"], c["n_pos"] * alike(p) - wl["P"] * wl["Q"],
            hw_layer(wl["P"], wl["Q"])[0] > wl["P"], c["n_kept"] * knob(p, "drains_per_word") % OUTPUT_BEAT_POSITIONS, raw % masters,
            row_gap(p, wl) and (wl["Q"] + wl["S"] - 1) % (AFEED_PACK * knob(p, "col_positions")),
            -(-raw // masters) % p["line"] == 0, c["n_pass"] * weighted_groups(p) // p["p_w"] * p["cols"] % p["wline"] == 0,
            len(tables), regular, next(u for u in (8, 4, 2, 1) if out % u == 0), pixel_channels(p, wl),
            raw % (2 * knob(p, "col_positions")) if knob(p, "col_positions") > 1 else 0,      # beats left over by the banks of a wide feeder
            # the banks of rows: which one a tile begins in, and the rows of the ring that no tile needs
            in_rows(p) and (wl["P"] % banks_of(p, wl), ring_rows(p, wl) - (input_pixels(p, wl) + (feeder_loops(p, wl)[0] > 1) * later_pixels(p, wl)) // input_row(p, wl)))


def check_layer(p: dict, wl: dict) -> tuple:
    """(layer, rule): the layer the simulation runs point p on, the same accelerator in every parameter.

    The smallest layer (fewest cycles) with the full layer's Q, R and S on which the modules are the full layer's
    (build_shape); then P, C and M, in this order, go back to their full size when the simulation stays within
    CHECK_HOURS, so that the counters reach their full width where that is cheap. The smallest layer is kept even when it
    takes longer: a smaller one would not check the same accelerator."""
    want, c, layer, few = build_shape(p, wl), core(p, strip(p, wl), 100), wl, simulated(p)
    if few != p:                                     # strips like the design's, but fewer
        p, wl = few, dict(wl, P=rows_cut(few) * strip(p, wl)["P"])
    pad, step = hw_channels(wl["M"], out_cols(p)) - wl["M"], pixel_channels(p, wl) * c["split"][0]
    spare = step * c["nch"] - wl["C"]                # the channels of zeros in the last chunks
    def same(w): return legal(p, w) is None and build_shape(p, w) == want
    def cycles(w): return all_cycles(p, w)
    # 17 groups of output channels reach every alignment build_shape asks for, and 4 chunks a group almost every one
    def smallest(chunks):
        small = (dict(wl, C=step * t - spare, M=n * out_cols(p) - pad, P=P) for t, n, P in itertools.product(
            chunks, range(1, min(m_blocks(p, wl), 17) + 1), range(1, wl["P"] + 1)))
        return min((w for w in small if w["M"] > 0 and w["C"] > 0 and same(w)), key=cycles, default=None)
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
