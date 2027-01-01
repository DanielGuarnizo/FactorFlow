"""What a point of the space IS as hardware, for a layer: the parameters' values, the positions a pass runs, which
(chunk, tap) pair each group computes and when, the words on the links, the body of the drains. The costs are in
cost.py, the limits in target.py's legal().
"""
from __future__ import annotations

import functools
import math

LANES = 16                     # values of a memory word of 512 bits, in fp32: the channels of a pixel and the products of a row group, at most
LEAST_LANES = 2                # products of a group: one isn't a sum
AFEED_PACK = 2                 # positions of a 1024-bit activation word
OUTPUT_BEAT_POSITIONS = 16     # positions of a 512-bit output beat
DRAIN_ACC_WORD = 8             # positions of an accumulator word on the grid
STREAM_LAST_W = 16             # the shipped drain writes one output beat for each input beat of the last pass
AFEED_MAX_K = 14               # positions of one iteration of the activation feeder, at most
ADDS_PER_COL, MULS_PER_COL = 15, 16             # one column of a group: 16 products and their adder tree
FUSED_SUM_BITS = 40            # a fused group's sum of a position, with its power, on the way to the drain
CHAIN_ADDERS_PER_COL = 17      # the adders Bambu is allowed for a column that also adds the group before it
FIFO_DEPTH = 32                # beats of every FIFO
LOAD_BEATS = 8                 # of a feeder's ports together, that an iteration of its load takes from streams: load_beats()
REQUEST_BEATS = 64             # a request of a port that is read as two streams: 4 KB, the most AXI allows
CONTROL_REGISTERS = 3          # on the way of the start and of the reset to each module, where the links have registers
DRAIN_MIN_ADDERS = 8

# The parameters a point may leave out, and what it means then. The key and the specification leave them out too.
KNOB_DEFAULTS = {"link_bits": 0, "grp_ctrl": "nested", "linear": False, "wline_count": 4, "reduce": "drain",
                 "drain_body": "shipped", "grp_coalesce": False, "grp_fuse_write": False, "grp_zero_reset": False,
                 "grp_lut_adders": 0, "p_out": 1, "write_outstanding": 16, "afeed_memory": "unaligned", "unit_cycles": 1,
                 "port_loaders": False, "port_streams": False, "m_groups": 1, "split": "", "col_positions": 1,
                 "link_registers": False, "drains_per_word": 1, "fused_sum": False,
                 "fused_lut_lanes": 0, "drain_blocks": False, "narrow_links": False, "narrow_pixels": False, "shared_ports": False,
                 "weights_on_demand": False, "one_state": False, "one_state_ports": False, "strips": 1, "slower": 0,
                 "taps_per_afeed": 1, "tiles": 1, "lanes": LANES, "out_rows": 1, "out_columns": 1, "wide_store": 0, "m_inside": False}


def knob(p: dict, k: str):
    return p.get(k, KNOB_DEFAULTS[k])


def is_flow(p: dict) -> bool:
    return knob(p, "grp_ctrl") == "flow"


def is_chain(p: dict) -> bool:
    return knob(p, "reduce") == "chain"


def pixels_in_halves(p: dict) -> bool:
    """Whether the two positions of a pair go to the groups one after the other. Groups of one state take them so."""
    return knob(p, "narrow_pixels") or knob(p, "one_state")


def halved(p: dict) -> bool:
    """Whether something beside an activation feeder cuts its words in halves: one of one state gives the positions one by one itself."""
    return pixels_in_halves(p) and not knob(p, "one_state_ports")


def sums_in_blocks(p: dict) -> bool:
    """Whether a drain's sums wait for the next pass in block RAM. Those of a drain of one state do: it has them in a FIFO beside it."""
    return knob(p, "drain_blocks") or knob(p, "one_state")


def zero_pass(p: dict) -> bool:
    """Whether the groups take a pass of zeros after the last weights: they ask for a word in every iteration, and one of one state doesn't."""
    return knob(p, "weights_on_demand") and not knob(p, "one_state")


def output_pieces(p: dict) -> int:
    """The positions of a drain's output word."""
    return OUTPUT_BEAT_POSITIONS // knob(p, "drains_per_word")


def layer_dims(wl: dict) -> tuple:
    return tuple(wl[k] for k in ("M", "C", "P", "Q", "R", "S"))


def rows_cut(p: dict) -> int:
    """The strips of rows that the output is computed in: those of every start of the kernel, one after the other."""
    return knob(p, "strips") * knob(p, "tiles")


def strip(p: dict, wl: dict) -> dict:
    """The layer of one strip: so many rows of the output, as many of them for each that is computed at the same time, and those of the input that they need. The last
    strip can have rows below the layer's, and a row positions beside it, so that each of those computed at the same time has as many. Everything about the hardware follows from this
    layer; the target's own functions get the whole one."""
    n, at_once, beside = rows_cut(p), knob(p, "out_rows"), knob(p, "out_columns")
    return wl if n * at_once * beside == 1 else {**wl, "P": -(-wl["P"] // (n * at_once)) * at_once, "Q": -(-wl["Q"] // beside) * beside}


def simulated(p: dict) -> dict:
    """Point p on the layer of its simulation: two starts are enough, because the hardware doesn't know how many there are, and four tiles of a start:
    the last ones find their rows in places of the ring that were used before."""
    return {**p, **{k: v for k, v in (("strips", 2), ("tiles", 4)) if knob(p, k) > v}}


def feeders_of(p: dict) -> int:
    """The activation feeders: one for every chunk computed at once and every tap of the filter, or for as many of the taps as share it."""
    taps, split = knob(p, "taps_per_afeed"), knob(p, "split")
    return p["groups"] if taps == 1 else int(split.split("x")[0]) if split else p["groups"] // taps


def groups_a_feeder(p: dict) -> int:
    """The groups of a set that a feeder gives its pixels: one for each tap that it serves, or fewer (packed())."""
    return p["groups"] // feeders_of(p)


def lane_sources(p: dict, wl: dict) -> list:
    """[[(row, column, first channel, channels), ...] for each group of a feeder]: from which of the taps that the feeder serves, and from which channels of a pixel, the lanes of a
    group come, in their order. A group for each tap, or the products of all taps one after the other, those of a column of the filter together: a group takes all that
    are of one column over one link, because their pixels come in the same cycle."""
    (rows, cols), each, n, lanes = filter_taps(p, wl), pixel_channels(p, wl), groups_a_feeder(p), knob(p, "lanes")          # for the first of the rows computed at the same time
    if n == rows * cols:
        return [[(r, s, 0, each)] for r in range(rows) for s in range(cols)]
    products = [(r, s, k) for s in range(cols) for r in range(rows) for k in range(each)]
    out = []
    for own in (products[u * lanes:(u + 1) * lanes] for u in range(n)):
        taps = dict.fromkeys((r, s) for r, s, _ in own)
        out.append([(r, s, min(k for *t, k in own if t == [r, s]), sum(t == [r, s] for *t, _ in own)) for r, s in taps])
    return out


def window_sources(p: dict, wl: dict, beside: int = 0) -> list:
    """lane_sources() of a feeder that reads the pixels of N positions side by side (out_columns) as one wide one: [[(row, window, first channel of the wide pixel, channels), ...] for each
    group]. Tap s of position N k + `beside` takes pixel (s + beside) mod N of a wide one, and that comes (s + beside) div N cycles after the one of position N k: its window. With N = 1 a
    window is a column of the filter. Where the pixels side by side are turned (columns_turn()), when a pixel comes depends on the pass and on s + beside: each has a window of its own."""
    N, each, turned = knob(p, "out_columns"), pixel_channels(p, wl), columns_turn(p, wl) > 0
    return [[(r, s + beside if turned else (s + beside) // N, (s + beside) % N * each + first, n) for r, s, first, n in own] for own in lane_sources(p, wl)]


def pixel_links(p: dict, wl: dict, beside: int = 0) -> list:
    """[[the lanes of a link, ...] for each group of a feeder]: the links that bring a group its pixels, one for each window it has a tap of (window_sources()). The last one has the
    lanes to spare, too, whose pixels are zeros."""
    out = []
    for own in window_sources(p, wl, beside):
        links = [sum(n for _, s, _, n in own if s == column) for column in dict.fromkeys(s for _, s, _, _ in own)]
        out.append(links[:-1] + [knob(p, "lanes") - sum(links[:-1])])
    return out


def link_ends(p: dict, wl: dict) -> tuple:
    """(the bits of the link that brings a feeder its pixels: those of a memory word that it uses, the links that bring a group its pixels, on average over the groups of a feeder)."""
    links = [x for n in range(knob(p, "out_columns")) for x in pixel_links(p, wl, n)]
    return 32 * pixel_channels(p, wl) * pixels_a_beat(p, wl), sum(map(len, links)) / len(links)


def pixels_a_beat(p: dict, wl: dict) -> int:
    """The pixels of a memory word: as many as fit. If those of several ports are put away together and positions side by side are computed at the same time, they are whole groups of so
    many pixels, and a memory gets whole parts of a word. Only a layer whose channels are half a word or fewer has more than one."""
    fit, N, ports = LANES // pixel_channels(p, wl), knob(p, "out_columns"), knob(p, "wide_store")
    if N == 1 or not ports:
        return fit
    part = min(N, 1 << fit.bit_length() - 1)               # of the pixels side by side, those that lie in one memory
    return next((n for n in range(fit, 0, -1) if n * ports % N == 0 and (part == N or n % part == 0)), part)


def pixels_at_once(p: dict, wl: dict) -> int:
    """The pixels that an activation feeder of one state puts away in a cycle: one, or all those that its ports bring in it (wide_store)."""
    return max(1, knob(p, "wide_store") * pixels_a_beat(p, wl))


def beats_of(p: dict, wl: dict, pixels: int) -> int:
    """The memory words of so many pixels of a chunk, which begin a new one."""
    return -(-pixels // pixels_a_beat(p, wl))


def port_share(p: dict, wl: dict, pixels: int) -> int:
    """Those of them that each memory port of an activation feeder of one state brings."""
    return -(-beats_of(p, wl, pixels) // ports_a_feeder(p))


def picks(p: dict, wl: dict) -> int:
    """Of how many pixels, or wide ones, that an activation feeder has put away together it chooses one."""
    return pixels_at_once(p, wl) // knob(p, "out_columns")


def pixel_memories(p: dict, wl: dict) -> tuple:
    """(how many memories a bank is, the pixels of a wide one in each): from a port of more than 512 bits Bambu can't take a pixel whole, so those of the positions side by side can lie apart."""
    N = knob(p, "out_columns")
    each = min(N, 1 << (LANES // pixel_channels(p, wl)).bit_length() - 1)
    return N // each, each


def _one_by_one(p: dict, wl: dict) -> bool:
    """Whether an activation feeder puts the pixels of a memory word away one by one."""
    return bool(knob(p, "one_state_ports")) and not knob(p, "wide_store") and pixels_a_beat(p, wl) > 1


def pixel_cycles(p: dict, wl: dict, pixels: int, port_cycles: float) -> float:
    """The cycles in which the memory ports of a feeder bring so many pixels of a chunk: those of their words, or one for each pixel if the feeder puts those of a word away one by one."""
    return max(port_share(p, wl, pixels) * port_cycles, pixels * _one_by_one(p, wl))


def pixels_on_port(p: dict, wl: dict, pixels: int, port_cycles: float) -> float:
    """The cycles that they take of a port with weights to bring as well: the words that fit the feeder's FIFO don't wait until it has put their pixels away."""
    return max(port_share(p, wl, pixels) * port_cycles, pixel_cycles(p, wl, pixels, port_cycles) - _one_by_one(p, wl) * pixels_a_beat(p, wl) * FIFO_DEPTH)


def in_rows(p: dict) -> bool:
    """Whether an activation feeder has the rows of the input in banks, one for each that it reads at the same time, and in a ring, where the rows of the
    next tile take the places of those that are over (src/generator/rows_feeder.py)."""
    return max(knob(p, k) for k in ("taps_per_afeed", "tiles", "out_rows", "out_columns")) > 1 or knob(p, "wide_store") > 0 or knob(p, "m_inside")


def banks_of(p: dict, wl: dict) -> int:
    """The rows of the input that an activation feeder reads at the same time: those of the filter that it serves, and one more for each further row of the output, whose
    pixels lie a row lower."""
    return filter_taps(p, wl)[0] + knob(p, "out_rows") - 1


def banks_turn(p: dict, wl: dict) -> bool:
    """Whether a row of the filter gets its pixels from one bank after the other. Not in a filter of one row: there are as many banks as rows of the output are computed at the same
    time, and each always has the pixels of the same one."""
    return banks_of(p, wl) > 1 and wl["R"] > 1


def pixel_streams(p: dict, wl: dict) -> list:
    """[[the number of the feeder's stream, for each position of the output that is computed at the same time: alike()], ...] for each group of a feeder: tap r of row p + n needs the
    pixels of tap r + n of row p, and tap s of position q + n those of tap s + n of position q, so groups that serve one tap each take the same stream. A stream is what goes to a group
    over all its links."""
    n, N, (rows, cols), served = knob(p, "out_rows"), knob(p, "out_columns"), filter_taps(p, wl), groups_a_feeder(p)
    across = cols + N - 1
    return [[(u // cols + o) * across + u % cols + i if served == rows * cols else (u * n + o) * N + i for o in range(n) for i in range(N)] for u in range(served)]


def alike(p: dict) -> int:
    """The positions of the output that are computed at the same time, in so many rows (out_rows) and so many columns (out_columns) of it. Each has groups and drains for itself; the
    weights are the same for all."""
    return knob(p, "out_rows") * knob(p, "out_columns")


def row_steps(p: dict, wl: dict) -> int:
    """The positions of a row that one of those side by side computes: strip() has made them as many for each."""
    return wl["Q"] // knob(p, "out_columns")


def columns_turn(p: dict, wl: dict) -> int:
    """By how many places at most an activation feeder turns the pixels of the positions side by side: a pass whose first tap is in column s of the filter begins s mod N places into a wide
    pixel. 0: every pass begins with a whole one."""
    N = knob(p, "out_columns")
    return max(s % N for s in range(0, wl["S"], rows_split(layer_dims(wl), p["groups"], knob(p, "split"))[2])) if N > 1 else 0


def windows(p: dict, wl: dict) -> int:
    """The windows that the taps of a feeder take the pixels of a row in, each a cycle after the one before (window_sources()): as many in every pass."""
    return (knob(p, "out_columns") + filter_taps(p, wl)[1] - 2 + columns_turn(p, wl)) // knob(p, "out_columns") + 1


def sets_of(p: dict) -> int:
    """The sets of compute groups, each with columns and drains of its own: m_groups for the output channels, and as many again for each position of the output that is computed at the
    same time. Set (k * out_rows + n) * out_columns + i has the output channels of set k, row n and column i."""
    return knob(p, "m_groups") * alike(p)


def group_modules(p: dict) -> int:
    """The compute groups of the array: `groups` that share the reduction, for each of its sets."""
    return p["groups"] * sets_of(p)


def weighted_groups(p: dict) -> int:
    """The compute groups that have weights of their own: those that compute the same output channels in other rows or columns of the output take the same words."""
    return p["groups"] * knob(p, "m_groups")


def group_dsps(p: dict) -> int:
    """The DSPs of a compute group whose sums are fused: one a product for its larger part, and one for the smaller parts of two channels'
    products, or for the last of an odd number, except in the lanes that make them in LUTs."""
    lanes = knob(p, "lanes")
    return knob(p, "col_positions") * (lanes * p["cols"] + max(0, lanes - knob(p, "fused_lut_lanes")) * ((p["cols"] + 1) // 2))


def out_cols(p: dict) -> int:
    """The output channels computed at once."""
    return p["cols"] * knob(p, "m_groups")


def ports_a_feeder(p: dict) -> int:
    """The memory ports of an activation feeder: those of wide_store, whose words it puts away at the same time, or masters_per_afeed."""
    return max(p["masters_per_afeed"], knob(p, "wide_store"))


def shared_ports(p: dict) -> int:
    """The memory ports that bring the pixels of an activation feeder and, behind them, the weights of a weight feeder: with
    shared_ports as many as there are of both."""
    return min(feeders_of(p) * ports_a_feeder(p), p["p_w"]) if knob(p, "shared_ports") else 0


def bundles_of(p: dict) -> int:
    """Memory ports: the activation feeders', one for each weight feeder, unless they share it, and one for each writer."""
    return feeders_of(p) * ports_a_feeder(p) + p["p_w"] - shared_ports(p) + knob(p, "p_out")


def weight_feeders(p: dict) -> bool:
    """Whether modules deal out the weights: not if they come as a stream, every port's are for one group and pixels don't come first."""
    return not knob(p, "port_streams") or group_modules(p) > p["p_w"] or shared_ports(p) > 0            # a port's own stream has one reader


def port_beats(p: dict, wl: dict) -> int:
    """The beats each memory port of an activation feeder reads in a start: for every chunk those of the first tile, and of each later one
    the pixels of the rows that it needs besides."""
    tiles, _, chunks, _ = feeder_loops(p, wl)
    return -(-chunks * (beats_of(p, wl, input_pixels(p, wl)) + (tiles - 1) * beats_of(p, wl, later_pixels(p, wl))) // ports_a_feeder(p))


def m_blocks(p: dict, wl: dict) -> int:
    """How many times the array's output channels the layer has."""
    return hw_channels(wl["M"], out_cols(p)) // out_cols(p)


def feeder_loops(p: dict, wl: dict) -> tuple:
    """The loops of a start as an activation feeder sees them, the outermost first: (tiles, how often it gives a tile again, chunks of input channels in a tile, passes over each). With the
    blocks of output channels outside the reductions it gives all the chunks of a tile again for every block. With the blocks inside it is done with a chunk before it takes the next
    one: then a chunk is to it what a tile is, if there is only one of these."""
    _, ppg, nch, _ = groups_of(layer_dims(wl), p["groups"], knob(p, "split"))
    tiles, blocks, each = knob(p, "tiles"), m_blocks(p, wl), ppg // nch
    if not knob(p, "m_inside"):
        return tiles, blocks, nch, each
    return (nch, 1, 1, each * blocks) if tiles == 1 else (tiles, 1, nch, each * blocks)


def later_pixels(p: dict, wl: dict) -> int:
    """The pixels of a chunk that a later one of the feeder's tiles needs besides those of the one before."""
    return wl["P"] * input_row(p, wl) if knob(p, "tiles") > 1 else input_pixels(p, wl)


def drain_loops(p: dict, wl: dict) -> tuple:
    """(groups of outputs of a start, the outputs of a group that a drain adds up at the same time): with the blocks of output channels inside the reductions, those of every block."""
    blocks, n = m_blocks(p, wl), column_positions(p, wl)
    return (knob(p, "tiles"), n * blocks) if knob(p, "m_inside") else (knob(p, "tiles") * blocks, n)


def input_row(p: dict, wl: dict) -> int:
    """The pixels of a row of the input, in the linear order of the positions, with those that fill its last words where a feeder puts whole words away."""
    at_once = pixels_at_once(p, wl)
    return -(-(wl["Q"] + wl["S"] - 1 + row_padding(p, wl)) // at_once) * at_once


def filter_taps(p: dict, wl: dict) -> tuple:
    """(rows, columns) of the filter whose pixels an activation feeder gives at the same time."""
    return rows_split(layer_dims(wl), p["groups"], knob(p, "split"))[1:] if knob(p, "taps_per_afeed") > 1 else (1, 1)


def pass_steps(p: dict, wl: dict) -> int:
    """The cycles an activation feeder of one state needs for a pass: a pixel goes to all the taps of a row of the filter at once, each takes those of
    its own window, and the windows of a row lie a pixel apart."""
    n = positions(p, wl)
    return n + -(-n // row_steps(p, wl)) * (windows(p, wl) - 1)


def ring_rows(p: dict, wl: dict) -> int:
    """The rows of a chunk in the memory of such a feeder: those of a tile, and the new ones of the next, which come while it is computed; as many in
    each bank."""
    banks, first = banks_of(p, wl), input_pixels(p, wl) // input_row(p, wl)
    return -(-(first + (later_pixels(p, wl) // input_row(p, wl) if feeder_loops(p, wl)[0] > 1 else 0)) // banks) * banks


def output_words(p: dict, n_pos: int) -> tuple:
    """(bits, a drain's words for a group of output channels, the memory words one of them of every drain of a writer
    makes). drains_per_word drains give a part each of a memory word; where the last word has fewer, zeros fill it."""
    share = knob(p, "drains_per_word")
    joined = drains_of(p) // knob(p, "p_out")
    return 32 * LANES // share, -(-n_pos * share // OUTPUT_BEAT_POSITIONS), -(-joined // share)


def port_word(p: dict) -> int:
    """The memory words that a merge gives a port's own stream together: a loop writes a FIFO once in two cycles, so two of them, if
    a word of every drain makes an even number. One of one state writes in every cycle."""
    joined = -(-(drains_of(p) // knob(p, "p_out")) // knob(p, "drains_per_word"))
    return 1 if joined % 2 or knob(p, "one_state_ports") else 2


def merge_word(p: dict) -> int:
    """The bits of the word a merge writes: a memory word, or with port_streams port_word() of them, each with a mark for the last
    one of a request."""
    return port_word(p) * (32 * LANES + 1) if knob(p, "port_streams") else 32 * LANES


def pieces(p: dict, wl: dict) -> dict:
    """{what a link carries: the pieces it sends a word in}: "sums" of a group for a drain, "weights" to a group, "outputs" of a drain,
    "beats" from a merge to its port, "pixels" of an activation feeder. With narrow_links as many as cycles pass between two words, so
    that so many times fewer wires do; else 1. A pass brings a group one word of weights for each output channel, and with one_state_ports
    its share of a chunk's pixels goes before them over the same port. An activation feeder writes two words in two cycles, and then none
    in two: with narrow_pixels what sends them holds one of them, and they go in halves. With one_state a drain gives an output word
    position by position."""
    pixels, one = {"pixels": AFEED_PACK if pixels_in_halves(p) else 1}, {"outputs": output_pieces(p)} if knob(p, "one_state") else {}
    if not knob(p, "narrow_links"):
        return {**dict.fromkeys(("sums", "weights", "outputs", "beats"), 1), **pixels, **one}
    share, free = knob(p, "drains_per_word"), column_positions(p, wl)
    if knob(p, "one_state_ports") and shared_ports(p):
        free -= pixels_on_port(p, wl, input_pixels(p, wl), 1) / feeder_loops(p, wl)[3]

    def cut(bits, cycles):
        return max(k for k in (1, 2, 4, 8) if k <= max(1, cycles) and bits % k == 0)
    return {"sums": 1 if knob(p, "one_state") else cut(link_words(p)[0], AFEED_PACK), "weights": cut(32 * knob(p, "lanes"), free // p["cols"]),
            "outputs": cut(32 * LANES // share, OUTPUT_BEAT_POSITIONS // share),
            "beats": port_word(p) if knob(p, "port_streams") else 1, **pixels, **one}


def writer_step(beats: int) -> int:
    """The beats of one iteration of a writer that stores `beats` of them."""
    return next(u for u in (8, 4, 2, 1) if beats % u == 0)


def columns(p: dict) -> int:
    """The columns of a set of groups: `cols` output channels, each on as many columns as it has position pairs at a time."""
    return p["cols"] * knob(p, "col_positions")


def drains_of(p: dict) -> int:
    """The drains: one for every column of every set."""
    return columns(p) * sets_of(p)


def hw_channels(M: int, cols: int) -> int:
    """The output channels computed: M in whole groups of cols (out_cols()). The added ones have zero weights and are dropped."""
    return -(-M // cols) * cols


# ---------------------------------------------------------------- the positions of a pass
def hw_layer(P: int, Q: int) -> tuple:
    """(P_hw, Q_hw): the output grid computed: Q even (two positions a word), then whole rows until the grid fills whole
    output beats. The host pads the input with zeros and drops the added positions."""
    Qh = Q + Q % AFEED_PACK
    Ph = P
    while (Ph * Qh) % OUTPUT_BEAT_POSITIONS:
        Ph += 1
    return Ph, Qh


def lin_npos(P: int, Q: int, W: int) -> int:
    """Linear positions: P*Q in row-major order, two a word across the ends of rows, in whole blocks of W."""
    n = P * Q + (P * Q) % AFEED_PACK
    return -(-n // W) * W


def positions(p: dict, wl: dict) -> int:
    """The positions of a pass, for each of those of the output that are computed at the same time."""
    if knob(p, "linear"):
        return lin_npos(wl["P"] // knob(p, "out_rows"), row_steps(p, wl), p["block_W"] * knob(p, "col_positions"))
    return math.prod(hw_layer(wl["P"], wl["Q"]))


def column_positions(p: dict, wl: dict) -> int:
    """The positions a column computes in a pass."""
    return positions(p, wl) // knob(p, "col_positions")


def afeed_k(p: dict, wl: dict):
    """Positions of an iteration of the activation feeder: the largest even divisor of a row. Rows of an odd length are
    streamed two at a time; None if two rows are more than an iteration can hold. The flow's feeder walks four by four."""
    if is_flow(p):
        return 4
    if knob(p, "linear") and wl["Q"] % 2:
        return 2 * wl["Q"] if 2 * wl["Q"] <= AFEED_MAX_K else None
    q = wl["Q"] + wl["Q"] % 2
    return max(k for k in range(2, AFEED_MAX_K + 1, 2) if q % k == 0)


def row_padding(p: dict, wl: dict) -> int:
    """Pixels added to a row of the input in an activation feeder. Memories by the address modulo n, the positions of a word,
    give a word at once if its pixels are in different ones. Across the end of a row they are if a row is as long as the
    positions of one, or longer by a multiple of n; and no word crosses it if n divides the positions."""
    n = AFEED_PACK * knob(p, "col_positions")
    if n == AFEED_PACK or knob(p, "afeed_memory") != "parity" or wl["Q"] % n == 0:
        return 0
    return (1 - wl["S"]) % n


def row_gap(p: dict, wl: dict) -> int:
    """Places left empty after a row in the memories of such a feeder, when n divides the positions of a row. If a row takes a
    multiple of n places, every word of a pass starts in the same memory, one of the first S, and its pixels are turned to
    their places by 0 to S - 1 of them instead of by any number. Only where that saves a level of multiplexers, and if every
    row begins at the first memory port."""
    n, S = AFEED_PACK * knob(p, "col_positions"), wl["S"]
    if n == AFEED_PACK or knob(p, "afeed_memory") != "parity" or wl["Q"] % n or (wl["Q"] + S - 1) % p["masters_per_afeed"]:
        return 0
    return (1 - S) % n if (S - 1).bit_length() < n.bit_length() - 1 else 0


def load_beats(p: dict, wl: dict) -> int:
    """The beats of its ports together that one iteration of a feeder's load takes: one for every memory its pixels are dealt to, or one
    of each port. As a loop takes a cycle for each beat of a port and one more, 8 where the ports are streams, which bring a beat a cycle;
    not in memories with places left empty, which are loaded row by row."""
    step = max(AFEED_PACK * knob(p, "col_positions") if knob(p, "afeed_memory") == "parity" else 1, p["masters_per_afeed"])
    return step if not knob(p, "port_streams") or row_gap(p, wl) else max(step, LOAD_BEATS)


def turns(p: dict, wl: dict) -> int:
    """How many different turns the pixels of a word need in a feeder of memories by the address modulo n: row_gap()."""
    n, S = AFEED_PACK * knob(p, "col_positions"), wl["S"]
    return min(S, n) if wl["Q"] % n == 0 and (S - 1 + row_gap(p, wl)) % n == 0 else n


def stored_pixels(p: dict, wl: dict) -> int:
    """Places one chunk takes in an activation feeder's memories: its pixels and the gaps between its rows."""
    pixels, gap = input_pixels(p, wl), row_gap(p, wl)
    return pixels + gap * (pixels // (wl["Q"] + wl["S"] - 1)) if gap else pixels


def input_pixels(p: dict, wl: dict) -> int:
    """Pixels of one chunk an activation feeder loads: the window of the positions it streams."""
    if knob(p, "linear"):
        return (-(-positions(p, wl) // row_steps(p, wl)) * knob(p, "out_rows") + wl["R"] - 1) * input_row(p, wl)
    Ph, Qh = hw_layer(wl["P"], wl["Q"])
    return (Ph + wl["R"] - 1) * (Qh + wl["S"] - 1)


# ---------------------------------------------------------------- the links and the drains
def link_words(p: dict) -> tuple:
    """(bits of a group -> drain word, words of a block). A group of one state gives a position a cycle, and that is its word."""
    if knob(p, "one_state"):
        return FUSED_SUM_BITS, 1
    block = (FUSED_SUM_BITS if knob(p, "fused_sum") else 32) * p["block_W"]
    bits = knob(p, "link_bits") or block
    return bits, block // bits


def drain_beat(p: dict) -> int:
    """Positions of a drain's input word."""
    return p["block_W"] // link_words(p)[1]


def drain_inputs(p: dict) -> int:
    """The groups a drain adds up; one when the groups are chained."""
    return 1 if is_chain(p) else p["groups"]


def drain_acc_word(p: dict) -> int:
    """Positions of an accumulator word."""
    wd = drain_beat(p)
    if knob(p, "drain_body") == "lean":
        return lean_drain(p)["pp"]
    if is_chain(p) and OUTPUT_BEAT_POSITIONS % wd == 0:
        return wd
    return math.gcd(wd, OUTPUT_BEAT_POSITIONS if knob(p, "linear") else DRAIN_ACC_WORD)


def lean_drain(p: dict) -> dict:
    """The lean drain: `pp` positions an iteration of 2 states, taken from the held beat by selecting ("select") or by
    shifting it ("shift"); the adders Bambu may use, the ones it builds; the cycles of an input beat."""
    wd, n = drain_beat(p), drain_inputs(p)
    if wd % 4 == 0:                         # two additions share a unit; reading the beat takes 2 states
        return dict(pp=4, slice="select", bambu_adders=4 * n, units=2 * n, beat_cycles=wd // 4 * 2 + 2.0)
    return dict(pp=2, slice="shift", bambu_adders=2 * n, units=2 * n, beat_cycles=wd // 2 * 2 + 1.0)


# ---------------------------------------------------------------- the (chunk, tap) pairs: the mapping on the rows
def chunk_loops(C: int, cg: int, each: int = 0) -> int:
    """The passes in which cg chunks at a time go over the C input channels: as few as chunks of `each` channels need, or of a whole memory word."""
    return -(-C // ((each or LANES) * cg))


def channels(C: int, cg: int, each: int = 0) -> int:
    """The channels of a chunk, and so of a pixel, where cg of them are computed at once: `each`, or as few as those passes need. So 16, if cg chunks of 16 divide C."""
    return each or -(-C // (cg * chunk_loops(C, cg)))


def chunk_of(split: str) -> int:
    """The channels of a chunk, if `split` names them: "1x3x3x2" has one chunk of 2 channels at a time. Else 0: channels()."""
    return int((split.split("x") + ["0"])[3]) if split else 0


def pixel_channels(p: dict, wl: dict) -> int:
    return _pixel_channels(wl["C"], wl["R"], wl["S"], p["groups"], knob(p, "split"))


@functools.lru_cache(maxsize=None)
def _pixel_channels(C: int, R: int, S: int, G: int, split: str) -> int:
    return channels(C, rows_split((1, C, 1, 1, R, S), G, split)[0], chunk_of(split))


def packed(taps: int, each: int) -> tuple:
    """(groups, lanes): the fewest groups for the products of so many taps of a pixel with `each` channels, which a feeder gives together, and the fewest lanes of theirs. The
    products lie one tap after the other, so a group can have some of several taps; the last one can have lanes to spare."""
    groups = -(-taps * each // LANES)
    return groups, max(LEAST_LANES, -(-taps * each // groups))


def first_split(C: int, R: int, S: int, G: int):
    """(cg, rg, sg) of G groups that take one tap of a chunk each, if nothing else is said: chunks of 16 channels first, then R, then S: as many chunks as possible, so that
    each feeder holds the fewest. None if they can't."""
    cg = math.gcd(G, max(1, C // LANES))
    rg = math.gcd(G // cg, R)
    sg = math.gcd(G // cg // rg, S)
    return (cg, rg, sg) if cg * rg * sg == G else None


def rows_split(layer: tuple, G: int, split: str = "") -> tuple:
    """(cg, rg, sg): how the rows split the reduction: as `split` says ("2x3x1": 2 chunks, 3 rows of the filter, 1 of its columns), or as first_split(). A fourth number is chunk_of()'s."""
    M, C, P, Q, R, S = layer
    out = tuple(map(int, split.split("x")[:3])) if split else first_split(C, R, S, G)
    assert out, (G, C, R, S)
    return out


@functools.lru_cache(maxsize=None)
def groups_of(layer: tuple, G: int, split: str = "") -> tuple:
    """(the pairs in pass order of everything that is computed at once, a tap of a chunk each; pairs of one; chunks of one; (cg, rg, sg)), as the mapping says it: the
    index on the rows (SARows) is the inner digit of each reduction dimension and the index in time (ABuf) the outer
    one. Number (c_g*rg + r_g)*sg + s_g, which is a group's if a group has one tap, runs in pass (ct, rt, st)
        chunk = ct*cg + c_g,  r = rt*rg + r_g,  s = st*sg + s_g."""
    M, C, P, Q, R, S = layer
    cg, rg, sg = rows_split(layer, G, split)
    nch = chunk_loops(C, cg, chunk_of(split))
    pairs = tuple(tuple((ct * cg + ci, rt * rg + ri, st * sg + si)
                        for ct in range(nch) for rt in range(R // rg) for st in range(S // sg))
                  for ci in range(cg) for ri in range(rg) for si in range(sg))
    return pairs, nch * (R // rg) * (S // sg), nch, (cg, rg, sg)


def group_pairs(wl: dict, G: int, split: str = "") -> list:
    """[[[chunk, r, s], ...] for each tap of a chunk that is computed at once], in pass order."""
    return [[list(t) for t in pairs] for pairs in groups_of(layer_dims(wl), G, split)[0]]


def chunk_passes(p: dict, wl: dict) -> list:
    """The passes of a group of output channels that are the first to need a chunk of their activation feeder, one for each."""
    chunks = [c for c, _, _ in group_pairs(wl, p["groups"], knob(p, "split"))[0]]
    return [chunks.index(c) for c in dict.fromkeys(chunks)]


def pixel_blocks(p: dict, wl: dict) -> list:
    """[(pass, beats)] of each memory port that brings the weights of the groups and the pixels of an activation feeder: behind the weights of which pass of a start the
    pixels of each chunk come, and how many. Those of the first tile come behind the first pass that needs the chunk. Those that a later tile needs besides are spread over
    the passes of the tile before it (the feeder takes no more than a tile ahead), and over the first tile's behind its own."""
    tiles, again, chunks, each = feeder_loops(p, wl)
    first, a_tile = [k * each for k in range(chunks)], again * chunks * each
    beats, later = (port_share(p, wl, pixels) for pixels in (input_pixels(p, wl), later_pixels(p, wl)))
    blocks = [(at, beats) for at in first]
    for t in range(tiles - 1):
        start = 0 if t else first[-1]
        blocks += [(t * a_tile + start + k * (a_tile - start) // len(first), later) for k in range(len(first))]
    return blocks


def slots(pairs) -> list:
    """The chunks a group's feeder holds, in the order of its buffer (first appearance)."""
    return list(dict.fromkeys(int(c) for c, _, _ in pairs))


def afeed_variants(gp) -> tuple:
    """(tables, group -> table): a table is (slot, r, s) for each pass; groups with the same table share one module."""
    tables, of = [], []
    for pairs in gp:
        at = {c: i for i, c in enumerate(slots(pairs))}
        t = [[at[int(c)], int(r), int(s)] for c, r, s in pairs]
        if t not in tables:
            tables.append(t)
        of.append(tables.index(t))
    return tables, of
