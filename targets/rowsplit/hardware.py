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
CHAIN_ADDERS_PER_COL = 17      # the adders Bambu is allowed for a column that also adds the group before it
FIFO_DEPTH = 32                # beats of every FIFO
CONTROL_REGISTERS = 3          # on the way of the start and of the reset to each module, where the links have registers
DRAIN_MIN_ADDERS = 8

# The parameters a point may leave out, and what it means then. The key and the specification leave them out too.
KNOB_DEFAULTS = {"link_bits": 0, "grp_ctrl": "nested", "linear": False, "wline_count": 4, "reduce": "drain",
                 "drain_body": "shipped", "grp_coalesce": False, "grp_fuse_write": False, "grp_zero_reset": False,
                 "grp_lut_adders": 0, "p_out": 1, "write_outstanding": 16, "afeed_memory": "unaligned", "unit_cycles": 1,
                 "port_loaders": False, "m_groups": 1, "split": "", "col_positions": 1,
                 "link_registers": False, "drains_per_word": 1}


def knob(p: dict, k: str):
    return p.get(k, KNOB_DEFAULTS[k])


def is_flow(p: dict) -> bool:
    return knob(p, "grp_ctrl") == "flow"


def is_chain(p: dict) -> bool:
    return knob(p, "reduce") == "chain"


def layer_dims(wl: dict) -> tuple:
    return tuple(wl[k] for k in ("M", "C", "P", "Q", "R", "S"))


def group_modules(p: dict) -> int:
    """The compute groups of the array: `groups` that share the reduction, for each of its m_groups sets of output channels."""
    return p["groups"] * knob(p, "m_groups")


def out_cols(p: dict) -> int:
    """The output channels computed at once."""
    return p["cols"] * knob(p, "m_groups")


def bundles_of(p: dict) -> int:
    """Memory ports: the activation feeders', one for each weight feeder and one for each writer."""
    return p["groups"] * p["masters_per_afeed"] + p["p_w"] + knob(p, "p_out")


def output_words(p: dict, n_pos: int) -> tuple:
    """(bits, a drain's words for a group of output channels, the memory words one of them of every drain of a writer
    makes). drains_per_word drains give a part each of a memory word; where the last word has fewer, zeros fill it."""
    share = knob(p, "drains_per_word")
    joined = drains_of(p) // knob(p, "p_out")
    return 32 * LANES // share, -(-n_pos * share // OUTPUT_BEAT_POSITIONS), -(-joined // share)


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
    """(bits of a group -> drain word, words of a block)."""
    block = 32 * p["block_W"]
    bits = knob(p, "link_bits") or block
    return bits, block // bits


def drain_beat(p: dict) -> int:
    """Positions of a drain's input word."""
    return link_words(p)[0] // 32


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
