"""What a point of the space IS as hardware, for a layer: the parameters' values, the positions a pass runs, which
(chunk, tap) pair each group computes and when, the words on the links, the body of the drains. The costs are in
cost.py, the limits in target.py's legal().
"""
from __future__ import annotations

import functools
import math

LANES = 16                     # channels of a row group: one 512-bit fp32 word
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
                 "weights_on_demand": False, "one_state": False, "one_state_ports": False, "strips": 1, "slower": 0}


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


def strip(p: dict, wl: dict) -> dict:
    """The layer of one start of the kernel: so many rows of the output, and those of the input that they need. The last strip can have rows
    below the layer's. Everything about the hardware follows from this layer; the target's own functions get the whole one."""
    return wl if knob(p, "strips") == 1 else {**wl, "P": -(-wl["P"] // p["strips"])}


def simulated(p: dict) -> dict:
    """Point p on the layer of its simulation: two strips are enough, because the hardware doesn't know how many there are."""
    return {**p, "strips": 2} if knob(p, "strips") > 2 else p


def group_modules(p: dict) -> int:
    """The compute groups of the array: `groups` that share the reduction, for each of its m_groups sets of output channels."""
    return p["groups"] * knob(p, "m_groups")


def group_dsps(p: dict) -> int:
    """The DSPs of a compute group whose sums are fused: one a product for its larger part, and one for the smaller parts of two channels'
    products, or for the last of an odd number, except in the lanes that make them in LUTs."""
    return knob(p, "col_positions") * (LANES * p["cols"] + (LANES - knob(p, "fused_lut_lanes")) * ((p["cols"] + 1) // 2))


def out_cols(p: dict) -> int:
    """The output channels computed at once."""
    return p["cols"] * knob(p, "m_groups")


def shared_ports(p: dict) -> int:
    """The memory ports that bring the pixels of an activation feeder and, behind them, the weights of a weight feeder: with
    shared_ports as many as there are of both."""
    return min(p["groups"] * p["masters_per_afeed"], p["p_w"]) if knob(p, "shared_ports") else 0


def bundles_of(p: dict) -> int:
    """Memory ports: the activation feeders', one for each weight feeder, unless they share it, and one for each writer."""
    return p["groups"] * p["masters_per_afeed"] + p["p_w"] - shared_ports(p) + knob(p, "p_out")


def weight_feeders(p: dict) -> bool:
    """Whether modules deal out the weights: not if they come as a stream, every port's are for one group and pixels don't come first."""
    return not knob(p, "port_streams") or group_modules(p) > p["p_w"] or shared_ports(p) > 0


def port_beats(p: dict, wl: dict, chunks: int) -> int:
    """The beats each memory port of an activation feeder reads, for `chunks` chunks."""
    return -(-chunks * input_pixels(p, wl) // p["masters_per_afeed"])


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
        _, ppg, nch, _ = groups_of(layer_dims(wl), p["groups"], knob(p, "split"))
        free -= input_pixels(p, wl) * nch / ppg

    def cut(bits, cycles):
        return max(k for k in (1, 2, 4, 8) if k <= max(1, cycles) and bits % k == 0)
    return {"sums": 1 if knob(p, "one_state") else cut(link_words(p)[0], AFEED_PACK), "weights": cut(32 * LANES, free // p["cols"]),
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
    return columns(p) * knob(p, "m_groups")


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
    if knob(p, "linear"):
        return lin_npos(wl["P"], wl["Q"], p["block_W"] * knob(p, "col_positions"))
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
        return (-(-positions(p, wl) // wl["Q"]) + wl["R"] - 1) * (wl["Q"] + wl["S"] - 1 + row_padding(p, wl))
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
def rows_split(layer: tuple, G: int, split: str = "") -> tuple:
    """(cg, rg, sg): how the G row groups split the reduction: as `split` says ("2x3x1": 2 chunks, 3 rows of the filter, 1 of
    its columns), or chunks of 16 channels first, then R, then S: as many chunks as possible, so that each group buffers the
    fewest."""
    M, C, P, Q, R, S = layer
    if split:
        return tuple(map(int, split.split("x")))
    cg = math.gcd(G, C // LANES)
    rg = math.gcd(G // cg, R)
    sg = math.gcd(G // cg // rg, S)
    assert cg * rg * sg == G, (G, C // LANES, R, S)
    return cg, rg, sg


@functools.lru_cache(maxsize=None)
def groups_of(layer: tuple, G: int, split: str = "") -> tuple:
    """(every group's pairs in pass order, pairs a group, chunks a group, (cg, rg, sg)), as the mapping says it: the
    index on the rows (SARows) is the inner digit of each reduction dimension and the index in time (ABuf) the outer
    one. Group (c_g*rg + r_g)*sg + s_g runs in pass (ct, rt, st)
        chunk = ct*cg + c_g,  r = rt*rg + r_g,  s = st*sg + s_g."""
    M, C, P, Q, R, S = layer
    nchunk = C // LANES
    cg, rg, sg = rows_split(layer, G, split)
    pairs = tuple(tuple((ct * cg + ci, rt * rg + ri, st * sg + si)
                        for ct in range(nchunk // cg) for rt in range(R // rg) for st in range(S // sg))
                  for ci in range(cg) for ri in range(rg) for si in range(sg))
    return pairs, nchunk * R * S // G, nchunk // cg, (cg, rg, sg)


def group_pairs(wl: dict, G: int, split: str = "") -> list:
    """[[[chunk, r, s], ...] for each group], each group's pairs in pass order."""
    return [[list(t) for t in pairs] for pairs in groups_of(layer_dims(wl), G, split)[0]]


def chunk_passes(p: dict, wl: dict) -> list:
    """The passes of a group of output channels that are the first to need a chunk of their activation feeder, one for each."""
    chunks = [c for c, _, _ in group_pairs(wl, p["groups"], knob(p, "split"))[0]]
    return [chunks.index(c) for c in dict.fromkeys(chunks)]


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
