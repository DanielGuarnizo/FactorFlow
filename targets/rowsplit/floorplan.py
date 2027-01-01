"""The floorplan: the region of the chip (SLR) every module sits in, and what that asks of the chip's routing.

A region holds the modules put in it, the FIFOs they read and the platform's own logic. A boundary between two regions
is crossed by every link and every memory port that connects the two sides: a memory port reaches down to the HBM, below
the first region. place() finds the floorplan that spreads the design best: of those that fit in every region, the one that
takes the smallest share of the wires, which is what the objective charges for.

The groups of a kernel are all alike, and so are its drains and its feeders, so a floorplan is counted, not listed: a
STATE is (A, y, F, m, w, d) with A[a][r] the groups whose activation feeder sits in region a and whose compute group in
region r, y[s] the drains of region s, F[k] the region of weight feeder k (which feeds groups k*gf ..., the groups being
numbered by region), m[k] and w[k] the regions of merge k and its writer (for the drains k*dm ..., numbered by region too),
d = 1 if a chain of groups runs downwards. With several sets of groups a state names every group: floorplan_sets.py.
"""
from __future__ import annotations

import functools

from boards.alveo_u55c import (HBM_SLR, N_SLR, PLATFORM_SLL, PLATFORM_WIRE, PLATFORM_WIRE_PER_BUNDLE, REGION_ROWS, REGION_WIRE, USABLE,
                               SITES, SLL_PER_BOUNDARY, platform)
from targets.rowsplit import cost
from targets.rowsplit.hardware import AFEED_PACK, LANES, alike, columns, groups_a_feeder, is_chain, knob, link_ends, link_words, merge_word, pieces, pixel_streams, ports_a_feeder, sets_of, shared_ports

BEAT_BITS = 32 * LANES
HANDSHAKE = 2                  # a FIFO's control wires
AXI_WIRES = {"read": BEAT_BITS + 70, "write": BEAT_BITS + 136}       # a memory port: its data, address and control
# The vertical wiring a kernel needs in a region, in tiles. The nets inside a module of N registers and LUTs: so much for each when
# they are local; in a large module the nets that cross it are longer than that, and they grow with its side, as the root of N
WIRE_PER_CELL, WIRE_ACROSS = 7.75, 0.023
# ... of a compute group that adds its products in one operation, N registers and LUTs: so much for each, and N times the second number.
# Every column takes the same activations, so the wires of a larger group are longer
FUSED_WIRE, FUSED_WIRE_GROWTH = 5.66, 5.13e-5
# ... of a group of one state so much of that: no register of it waits for an enable that goes to all of them
ONE_STATE_WIRE = 0.761
# ... of the modules beside the groups when the memory ports are not in them (port_loaders): for each register and LUT, for each block RAM
SMALL_WIRE_PER_CELL, WIRE_PER_BRAM = 3.0, 1050
# The rows a link runs in the region of each of its ends, for each bit: if its other end is in the same region, and if it is in another, without
# and with registers at the boundaries (link_registers; without them only the average is known). It takes all the rows of a region between the two
WIRE_PER_LINK_END = {False: (34.5, 34.5), True: (12, 70)}
# ... and so many more in a group that gets a feeder's pixels over the wires it shares with other groups: they go on from one to the next
SHARED_LINK_ROWS = 42
# The wiring is not spread evenly: the densest 64 x 64 tiles of a region need so many times its average, and are full first
WIRE_PEAK = 1.88
ROUNDING = 1e-3                # place() rounds the modules' sizes, and the score that it compares: its wiring can be so much below least_wires()'s and Shape.least()'s
RESOURCES = ("lut", "dsp", "bram", "wiring")
REGIONS = range(N_SLR)


def module_wire(cells: float, bram: float = 0, form: str = "") -> float:
    """The vertical wiring of the nets inside a module of so many registers and LUTs. form: "fused", a compute group that adds its
    products in one operation, and "one", such a group of one state; "small", a module beside the groups that holds no memory port."""
    if form in ("fused", "one"):
        return cells * (FUSED_WIRE + FUSED_WIRE_GROWTH * cells) * (ONE_STATE_WIRE if form == "one" else 1)
    if form == "small":
        return SMALL_WIRE_PER_CELL * cells + WIRE_PER_BRAM * bram
    return cells * max(WIRE_PER_CELL, WIRE_ACROSS * cells ** 0.5)


def compositions(n: int, k: int = N_SLR) -> list:
    """Every way to put n equal things in k regions."""
    return [(n,)] if k == 1 else [(i,) + r for i in range(n + 1) for r in compositions(n - i, k - 1)]


@functools.lru_cache(maxsize=64)
def groups_in_regions(n: int):
    """compositions(), as an array."""
    import numpy as np
    X = np.indices((n + 1,) * (N_SLR - 1)).reshape(N_SLR - 1, -1)
    rest = n - X.sum(0)
    return np.vstack((X, rest))[:, rest >= 0].T.astype(float)


class Shape:
    """All a floorplan depends on: how many modules of each kind, their sizes, the width of their links."""

    def __init__(self, G, cols, p_w, masters, link, sizes, chain=False, p_out=1, K=1, loaders=False, pairs=1, share=1, out=BEAT_BITS, fused=False,
                 cut=(), shared=0, registers=False, one=False, taps=1, lanes=LANES, pixels=(BEAT_BITS, 1.0), streams=(), alike=1):
        # with loaders every memory port stays in the region of the HBM, and a FIFO leads from there to an activation feeder. pixels: hardware.link_ends()
        # streams: hardware.pixel_streams(), if several rows of the output are computed at the same time (alike); else each group of a feeder has one, the same in all sets
        pixel_bits, ends = pixels
        self.loaders, self.input_wires = loaders, pixel_bits + HANDSHAKE if loaders else AXI_WIRES["read"]
        self.near, far = WIRE_PER_LINK_END[registers]
        self.away = far - self.near        # what a bit takes more in the region of an end when it leaves the region
        cut = {**dict.fromkeys(("sums", "weights", "outputs", "beats", "pixels"), 1), **dict(cut)}       # the pieces of each link's words (hardware.pieces())
        self.G, self.cols, self.p_w, self.masters, self.chain, self.K = G, cols, p_w, masters, chain, K
        self.alike = alike             # so many groups one after the other get the same weights, over the same wires: those of the rows of the output computed at the same time
        self.taps, self.feeders, self.streams = taps, G // taps, streams         # an activation feeder has a word for each of so many groups of a set
        own = len({s for rows in streams for s in rows}) if streams else taps
        self.p_out, self.dm, self.gf, self.bundles = p_out, cols * K // p_out, G * K // p_w, self.feeders * masters + p_w - shared + p_out
        # the bits of a word, and its pieces: of a group's sums, of an activation feeder (`pairs` pairs of positions), of weights, of a
        # drain (of a memory word that `share` drains fill) and of a merge (hardware.merge_word())
        sums, word, beat = (link, cut["sums"]), (AFEED_PACK * pairs * 32 * lanes, cut["pixels"]), (32 * lanes, cut["weights"])
        part, out = (BEAT_BITS // share, cut["outputs"]), (out, cut["beats"])
        self.link, self.word, self.beat, self.part, self.out = (bits // k for bits, k in (sums, word, beat, part, out))      # the wires
        self.one_way = not registers or word[1] > 1     # the groups of a feeder get the pixels over the same wires, however many they are

        def use(kind, reads=(), writes=(), has=False, shared=0):     # a module and the FIFOs it reads: (LUT, DSP, block RAM, wiring); of a link: how many, the bits, the pieces
            lut, dsp, bram, ff = sizes[kind]
            group = kind in ("grp", "grpc")
            inside = module_wire(lut + ff, bram, "one" if group and one else "fused" * fused if group else "small" * loaders)
            lut += sum(n * cost.fifo_lut(bits) for n, bits, _ in reads) + sum(n * cost.pieces_lut(bits, k, has) for n, bits, k in writes)
            ends = sum(n * (bits // k + HANDSHAKE) for n, bits, k in (*reads, *writes))
            return lut, dsp, bram, inside + self.near * ends + SHARED_LINK_ROWS * shared
        port = {k: (1, bits - HANDSHAKE, 1) for k, bits in AXI_WIRES.items()}      # its end at the HBM is the platform's
        taken = (word[0] // word[1], 1) if one else word           # a group of one state takes the pieces, and a drain has its words cut
        more = ((ends - 1, 0, 1),) * (ends > 1)                    # the FIFOs of a group's other links
        self.grp = use("grp", ((1, *taken), *more, (1, *beat)), ((cols, *sums),), shared=(self.word + HANDSHAKE) * (registers and self.one_way and taps * K > own) + (self.beat + HANDSHAKE) * (registers and alike > 1))
        self.grpc = use("grpc", ((1, *taken), (1, *beat), (cols, *sums)), ((cols, *sums),)) if chain else self.grp      # a group chained to the one before it
        self.drain = use("drain", ((1 if chain else G, *sums),), ((1, *part),), has=one)
        # with the control wires of each group's FIFO
        self.afeed = use("afeed", ((masters, pixel_bits, 1),) if loaders else (),
                         (*(((own, self.word, 1), (taps * K - own, 0, 1)) if self.one_way else ((taps * K, self.word, 1),)), *(((taps * K * (ends - 1), 0, 1),) * (ends > 1)),
                          *([] if loaders else [port["read"]] * masters)))
        self.wfeed = use("wfeed", (), ((self.gf // alike, *beat), (self.gf - self.gf // alike, 0, 1), port["read"]))
        lut, *others = self.wfeed                                  # and in the FIFOs of the other groups that take a word the memories for its pieces
        self.wfeed = lut + (self.gf - self.gf // alike) * cost.pieces_lut(*beat, True), *others
        self.merge, self.writer = use("merge", ((self.dm, *part),), ((1, *out),)), use("writer", ((1, *out),), (port["write"],))
        self.capacity = [tuple(n * USABLE[r] for n, r in zip(s, RESOURCES)) + (REGION_WIRE / WIRE_PEAK,) for s in SITES]
        self.platform = [p + (wires,) for p, wires in zip(platform(self.bundles), platform_wires(self.bundles))]
        if loaders:
            load = use("aload", (), ((1, pixel_bits, 1), port["read"]))
            behind = (0, 0, 0, self.near * (pixel_bits + HANDSHAKE))     # the weight feeder of a shared port passes on the pixels
            self.platform[HBM_SLR] = tuple(x + (self.feeders * masters - shared) * y + shared * z for x, y, z in zip(self.platform[HBM_SLR], load, behind))

    # ---- the cost of a state
    def feeds(self, x, d) -> list:
        """For each weight feeder, how many of its groups each region holds; x: the groups of each region."""
        regions = [r for r in REGIONS for _ in range(x[r])][::-1 if d else 1]
        return [[regions[k * self.gf:(k + 1) * self.gf].count(r) for r in REGIONS] for k in range(self.p_w)]

    def joins(self, y) -> list:
        """For each merge, how many of its drains each region holds; y: the drains of each region."""
        regions = [s for s in REGIONS for _ in range(y[s])]
        return [[regions[k * self.dm:(k + 1) * self.dm].count(s) for s in REGIONS] for k in range(self.p_out)]

    @staticmethod
    def chain_ends(x, d) -> tuple:
        """The regions of a chain's first and last group."""
        used = [r for r in REGIONS if x[r]]
        return (used[-1], used[0]) if d else (used[0], used[-1])

    def shares(self, state) -> tuple:
        """(for each region its share of every one of RESOURCES, for each boundary the share of its wires)."""
        A, y, F, m, w, d = state
        x, na = [sum(A[a][r] for a in REGIONS) for r in REGIONS], [sum(row) for row in A]
        head, last = self.chain_ends(x, d) if self.chain else (None, None)
        fill = []
        for s in REGIONS:
            n = ((x[s] - (s == head), self.grpc), (s == head, self.grp), (na[s], self.afeed), (y[s], self.drain),
                 (F.count(s), self.wfeed), (m.count(s), self.merge), (w.count(s), self.writer), (1, self.platform[s]))
            fill.append([sum(k * u[r] for k, u in n) / self.capacity[s][r] for r in range(len(RESOURCES))])
        link, beat, part, out = (x + HANDSHAKE for x in (self.link, self.beat, self.part, self.out))
        over, feeds, joins = [], self.feeds(x, d), self.joins(y)
        for b in range(N_SLR - 1):                           # the boundary between regions b and b + 1
            below, drains = sum(x[:b + 1]), sum(y[:b + 1])
            if self.chain:         # one hop of the chain, and the last group's links to the drains
                v = link * (self.cols * (0 < below < self.G) + (self.cols - drains if last <= b else drains))
            else:
                v = link * (below * (self.cols - drains) + (self.G - below) * drains)
            v += (self.word + HANDSHAKE) * sum(A[a][r] for a in REGIONS for r in REGIONS if (a <= b) != (r <= b))
            v += beat * sum(sum(n[b + 1:]) if f <= b else sum(n[:b + 1]) for n, f in zip(feeds, F))
            v += sum(part * (sum(n[b + 1:]) if i <= b else sum(n[:b + 1])) + out * ((i <= b) != (o <= b)) for n, i, o in zip(joins, m, w))
            v += self.input_wires * self.masters * sum(na[b + 1:]) + AXI_WIRES["read"] * sum(f > b for f in F) \
                + AXI_WIRES["write"] * sum(o > b for o in w)
            over.append(v)
        for s in REGIONS:                                    # the ends in region s whose other end is in another one
            fill[s][-1] += self.away * (sum(over[max(s - 1, 0):s + 1])) / self.capacity[s][-1]
        for s in range(1, N_SLR - 1):                        # the bits that pass through region s, from below it to above it
            def pairs(n, k):       # of n[r] things of each region r and k[r] of others, the pairs on opposite sides of s
                return sum(n[:s]) * sum(k[s + 1:]) + sum(n[s + 1:]) * sum(k[:s])
            at = [[r == t for r in REGIONS] for t in REGIONS]
            v = link * (self.cols * (not x[s] and pairs(x, x) > 0) + pairs(at[last], y) if self.chain else pairs(x, y))
            v += (self.word + HANDSHAKE) * sum(pairs(at[a], A[a]) for a in REGIONS)
            v += beat * sum(pairs(at[f], n) for n, f in zip(feeds, F))
            v += sum(part * pairs(at[i], n) + out * pairs(at[i], at[o]) for n, i, o in zip(joins, m, w))
            v += self.input_wires * self.masters * pairs(at[HBM_SLR], na) + AXI_WIRES["read"] * sum(pairs(at[HBM_SLR], at[f]) for f in F)
            v += AXI_WIRES["write"] * sum(pairs(at[HBM_SLR], at[o]) for o in w)
            fill[s][-1] += (REGION_ROWS - 2 * self.away) * v / self.capacity[s][-1]          # (it was counted as two ends above)
        return fill, [(v + PLATFORM_SLL[b]) / SLL_PER_BOUNDARY for b, v in enumerate(over)]

    def score(self, state) -> tuple:
        """What the objective charges for a floorplan first: (how far it is over what a region has, the largest share of the
        wires, the sum of the regions' and the boundaries')."""
        fill, cross = self.shares(state)
        every = [max(f) for f in fill] + cross
        return max(round(max(every), 4), 1), round(max([f[-1] for f in fill] + cross), 4), round(sum(every), 4)

    # ---- what no floorplan goes below
    def least(self) -> float:
        """The share of the wires that every floorplan takes at least, infinite if none fits: of a kernel whose memory ports all stay in the region of the HBM, for every way to deal its groups
        to the regions. Over a boundary go, wherever the other modules sit, the weights of the groups beyond it, each word once for the groups that share it; their pixels, which a word or
        their feeder brings; and of each set the sums of its groups on one side, or the words of its drains. The rest of the wiring is spread evenly."""
        import numpy as np
        if self.chain or not self.loaders:
            return 0.0
        grp, drain, afeed, wfeed, merge, writer, site = (np.array(u, float) for u in (self.grp, self.drain, self.afeed, self.wfeed, self.merge, self.writer, self.capacity))
        fixed = np.array(self.platform, float)
        fixed[HBM_SLR] += self.p_w * wfeed + self.p_out * writer
        rest = self.feeders * afeed + self.cols * self.K * drain + self.p_out * merge
        X = groups_in_regions(self.G * self.K)
        used = X[:, :, None] * grp + fixed                                       # [way][region][resource]
        fits = (used <= site)[..., :-1].all((1, 2)) & (used.sum(1) + rest <= site.sum(0))[:, :-1].all(1)
        if not fits.any():
            return float("inf")
        X, used = X[fits], used[fits]
        link, G = self.link + HANDSHAKE, self.G
        a_drain = min(self.part + HANDSHAKE, (self.out + HANDSHAKE) / self.dm)   # its words, before or behind its merge
        a_group = min(self.input_wires * self.masters / (self.taps * self.K), self.word / (self.most_readers() if self.one_way else 1) + HANDSHAKE)         # its pixels

        def weights(n): return self.beat * np.ceil(n / self.alike) + HANDSHAKE * n

        def of_set(n): return self.cols * np.minimum(link * n, link * (G - n) + a_drain)
        over = [weights(n) + a_group * n + n // G * of_set(G) + of_set(n % G) for n in (X[:, b + 1:].sum(1) for b in range(N_SLR - 1))]
        wiring = used[..., -1]
        for s in REGIONS:
            wiring[:, s] += self.away * sum(over[max(s - 1, 0):s + 1])
        for s in range(HBM_SLR + 1, N_SLR - 1):                                   # the weights that pass through a region
            wiring[:, s] += (REGION_ROWS - 2 * self.away) * weights(X[:, s + 1:].sum(1))
        levels = (wiring / site[:, -1]).max(1), (wiring.sum(1) + rest[-1]) / site[:, -1].sum(), *((v + PLATFORM_SLL[b]) / SLL_PER_BOUNDARY for b, v in enumerate(over))
        return float(np.maximum.reduce(levels).min()) * (1 - ROUNDING)

    def most_readers(self) -> int:
        """The groups that a word of an activation feeder goes to, at most."""
        return self.K

    # ---- the search
    def near_feeders(self, x, d) -> list:
        """The region of each weight feeder where its own wires are fewest."""
        def wires(n, f):
            return sum((self.beat + HANDSHAKE) * (sum(n[b + 1:]) if f <= b else sum(n[:b + 1])) + AXI_WIRES["read"] * (f > b)
                       for b in range(N_SLR - 1))
        return [min(REGIONS, key=lambda f: (wires(n, f), f)) for n in self.feeds(x, d)]

    def starts(self) -> list:
        """The best of every split of the groups and of the drains over the regions and every place of the merges, together (and
        of a single weight feeder), with the writers at the HBM: one state for each way to put the activation feeders of a
        region's groups beside them or further down, towards the HBM. (The links that pass through a region are left out here;
        best() counts them.)"""
        import numpy as np
        X, Y = np.array(compositions(self.G)), np.array(compositions(self.cols))
        cap = np.array(self.capacity, float)
        grp, grpc, drain, afeed, wfeed, merge, writer = (np.array(u, float) for u in (
            self.grp, self.grpc, self.drain, self.afeed, self.wfeed, self.merge, self.writer))
        link, beat, wide, part, out = (x + HANDSHAKE for x in (self.link, self.beat, self.word, self.part, self.out))
        one = np.eye(N_SLR)
        xl, yl = ([Z[:, :b + 1].sum(1) for b in range(N_SLR - 1)] for Z in (X, Y))
        # the parts of a region's fill and of a boundary's wires that depend on the merge (last axis: the resources)
        fixed = self.p_out * (one[:, :, None] * merge + one[0][None, :, None] * writer) + np.array(self.platform, float)[None]
        to_merge = [part * np.where(np.arange(N_SLR) <= b, (self.cols - yl[b])[:, None], yl[b][:, None])
                    + out * self.p_out * (np.arange(N_SLR) > b) for b in range(N_SLR - 1)]
        best = {}
        for d in ((0, 1) if self.chain else (0,)):
            if self.chain:
                head, last = np.array([self.chain_ends(x, d) for x in X]).T
                groups = X[:, :, None] * grpc + one[head][:, :, None] * (grp - grpc)
                between = [link * (self.cols * ((xl[b] > 0) & (xl[b] < self.G))[:, None]
                                   + np.where((last <= b)[:, None], self.cols - yl[b], yl[b])) for b in range(N_SLR - 1)]
            else:
                groups = X[:, :, None] * grp
                between = [link * (xl[b][:, None] * (self.cols - yl[b]) + (self.G - xl[b])[:, None] * yl[b])
                           for b in range(N_SLR - 1)]
            places = [[(HBM_SLR,) * self.p_w] * len(X)] if self.loaders else [[(f,)] * len(X) for f in REGIONS] if self.p_w == 1 else [[tuple(self.near_feeders(x, d)) for x in X]]
            feeders = []
            for F in places:       # (the regions, the feeders in each region, their wires over each boundary)
                n, f = np.array([self.feeds(x, d) for x in X]), np.array(F)
                feeders.append((F, one[f].sum(1), [(beat * np.where(f <= b, n[:, :, b + 1:].sum(2), n[:, :, :b + 1].sum(2))
                                                    + AXI_WIRES["read"] * (f > b)).sum(1) for b in range(N_SLR - 1)]))
            for down in ((0, 1, 2), (0, 1, 1), (0, 1, 0), (0, 0, 2), (0, 0, 1), (0, 0, 0)):       # each region's groups' feeders
                at = X @ one[list(down)]
                split = [sum(X[:, r] for r in REGIONS if down[r] <= b < r) + 0 * X[:, 0] for b in range(N_SLR - 1)]
                for F, n_wfeed, w_wires in feeders:
                    fill = ((groups + at[:, :, None] * afeed + n_wfeed[:, :, None] * wfeed) / cap)[:, None, None] \
                        + (Y[:, :, None] * drain / cap)[None, :, None] + (fixed / cap)[None, None]
                    over = [(between[b] + (wide * split[b] + w_wires[b] + self.input_wires * self.masters * at[:, b + 1:].sum(1))[:, None])[:, :, None] + to_merge[b]
                            for b in range(N_SLR - 1)]
                    for s in REGIONS:
                        fill[..., s, -1] += self.away * sum(over[max(s - 1, 0):s + 1]) / cap[s, -1]
                    every, wires = [fill.max(-1)], [fill[..., -1]]
                    every += [((v + PLATFORM_SLL[b]) / SLL_PER_BOUNDARY)[..., None] for b, v in enumerate(over)]
                    wires = np.concatenate(wires + every[1:], -1)
                    every = np.concatenate(every, -1)
                    top, total = np.round(every.max(-1), 4).ravel(), np.round(every.sum(-1), 4).ravel()
                    key = np.maximum(top, 1), np.round(wires.max(-1), 4).ravel(), total
                    i = int(np.lexsort(key[::-1])[0])
                    key = tuple(float(k[i]) for k in key)
                    if down not in best or key < best[down][0]:
                        xi, yi, m = np.unravel_index(i, every.shape[:3])
                        A = [[int(X[xi][r]) * (down[r] == a) for r in REGIONS] for a in REGIONS]
                        best[down] = key, (A, [int(v) for v in Y[yi]], list(F[xi]), [int(m)] * self.p_out, [0] * self.p_out, d)
        return [state for _, state in best.values()]

    def moves(self, state):
        """Every state one step away: a group, a drain, a feeder, a merge or a writer elsewhere."""
        A, y, F, m, w, d = state
        cells = [(a, r) for a in REGIONS for r in REGIONS]
        for a, r in cells:
            for a2, r2 in cells if A[a][r] else ():
                if (a2, r2) != (a, r):
                    B = [row[:] for row in A]
                    B[a][r] -= 1
                    B[a2][r2] += 1
                    yield B, y, F, m, w, d
        for s in REGIONS:
            for t in REGIONS:
                if s != t and y[s]:
                    z = y[:]
                    z[s] -= 1
                    z[t] += 1
                    yield A, z, F, m, w, d
        for t in REGIONS:
            for k in range(len(F)):
                if F[k] != t and not self.loaders:
                    yield A, y, F[:k] + [t] + F[k + 1:], m, w, d
            for k in range(self.p_out):
                if m[k] != t:
                    yield A, y, F, m[:k] + [t] + m[k + 1:], w, d
                if w[k] != t and not self.loaders:
                    yield A, y, F, m, w[:k] + [t] + w[k + 1:], d

    def best(self) -> tuple:
        """The best of the starts, each moved one step at a time as long as that helps."""
        found = []
        for i, state in enumerate(self.starts()):
            score = self.score(state)
            while True:
                step = min(((self.score(s), j, s) for j, s in enumerate(self.moves(state))), key=lambda x: x[:2])
                if step[0] >= score:
                    break
                score, state = step[0], step[2]
            found.append((score, i, state))
        return min(found, key=lambda x: x[:2])[2]

    # ---- the floorplan as the rest of FactorFlow uses it
    def cut_bits(self, state) -> int:
        """The most link bits that enter one drain (in a chain: the adders of one group) from other regions."""
        A, y, d = state[0], state[1], state[5]
        x = [sum(A[a][r] for a in REGIONS) for r in REGIONS]
        if not self.chain:
            return max((self.G - x[s]) * self.link for s in REGIONS if y[s])
        last = self.chain_ends(x, d)[1]
        return max(self.cols * self.link * (max(x) < self.G), self.link * (y[last] < self.cols))

    def regions(self, state) -> dict:
        """{module instance: its region}."""
        A, y, F, m, w, d = state
        groups = sorted((r, a) for a in REGIONS for r in REGIONS for _ in range(A[a][r]))[::-1 if d else 1]
        at = {name: s for g, (r, a) in enumerate(groups) for name, s in ((f"afeed{g}", a), (f"grp{g}", r), (f"wpace{g}", r))}
        at.update((f"aload{g}_{i}", HBM_SLR) for g in range(self.G * self.loaders) for i in range(self.masters))
        at.update((f"drain{c}", s) for c, s in enumerate(s for s in REGIONS for _ in range(y[s])))
        at.update((f"{n}{k}" if self.p_w > 1 else n, f) for n in ("wfeed", "wload") for k, f in enumerate(F))
        at.update((f"{n}{k}" if self.p_out > 1 else n, s) for n, places in (("merge", m), ("writer", w)) for k, s in enumerate(places))
        return at


def shape_for(*shape, **options) -> Shape:
    """The Shape of these modules; with several sets of groups, or groups that share a feeder, one whose states name every group."""
    from targets.rowsplit.floorplan_sets import Sets
    return (Sets if shape[-1] > 1 or options.get("taps", 1) > 1 else Shape)(*shape, **options)


def shape_of(p: dict, wl: dict, sizes: dict) -> tuple:
    """What shape_for() takes for a point whose modules have these sizes."""
    return ((p["groups"], columns(p), p["p_w"], ports_a_feeder(p), link_words(p)[0], sizes, is_chain(p), knob(p, "p_out"), sets_of(p)),
            {"loaders": knob(p, "port_loaders"), "pairs": knob(p, "col_positions"), "share": knob(p, "drains_per_word"), "out": merge_word(p),
             "fused": knob(p, "fused_sum"), "cut": tuple(pieces(p, wl).items()),
             "shared": shared_ports(p), "registers": knob(p, "link_registers"), "one": knob(p, "one_state"), "taps": groups_a_feeder(p),
             "lanes": knob(p, "lanes"), "pixels": link_ends(p, wl), **({"streams": tuple(map(tuple, pixel_streams(p, wl))), "alike": alike(p)} if alike(p) > 1 else {})})


@functools.lru_cache(maxsize=None)
def _place(shape, options) -> dict:
    s = shape_for(*(dict(x) if isinstance(x, tuple) else x for x in shape), **dict(options))
    state = s.best()
    fill, cross = s.shares(state)
    return {"state": state, "cut_bits": s.cut_bits(state), "regions": s.regions(state),
            "fill": [dict(zip(RESOURCES, f)) for f in fill], "crossings": cross}


def rounded(sizes: dict) -> tuple:
    """The modules' sizes as place() takes them, so that designs which are alike share a floorplan: to halves, because a small memory is half a block RAM."""
    return tuple((k, tuple(round(2 * x) / 2 for x in v)) for k, v in sizes.items())


def _shape(p: dict, wl: dict) -> tuple:
    shape, options = shape_of(p, wl, rounded(cost.module_sizes(p, wl)))
    return shape, tuple(options.items())


def no_floorplan_beats(p: dict, wl: dict) -> float:
    """The share of the wires that place() finds at least for a point (Shape.least()): infinite if it fits nowhere."""
    shape, options = _shape(p, wl)
    return shape_for(*(dict(x) if isinstance(x, tuple) else x for x in shape), **dict(options)).least()


def place(p: dict, wl: dict) -> dict:
    """The best floorplan of a point: {"regions": {instance: region}, "fill": each region's share of every one of
    RESOURCES, "crossings": the share of each boundary's wires, "cut_bits": the link bits that enter one drain from other regions}."""
    return _place(*_shape(p, wl))


# ---------------------------------------------------------------- what the routing asks of the chip
def routing_of(fp: dict) -> dict:
    """{resource: used / what a design can use of it}: of the fullest region, and "crossings" of the fullest boundary. Above 1 the
    design cannot be built for its clock."""
    return {**{r: max(f[r] for f in fp["fill"]) for r in RESOURCES}, "crossings": max(fp["crossings"])}


def wires_of(fp: dict) -> dict:
    """The shares of the chip's wires that are taken, the shell's included: of the region that needs most of its own, and
    of the boundary crossed most."""
    return {"region wires": max(f["wiring"] for f in fp["fill"]),
            "boundary wires": max(fp["crossings"])}


def wiring_of(p: dict, wl: dict, sizes: dict) -> list:
    """[the vertical wiring of the kernel's own modules and links, what the platform takes in each region], wherever the
    modules sit: links that pass through a region add to it. A sum of terms of the feeders and of the rest."""
    shape, options = shape_of(p, wl, sizes)
    s = shape_for(*shape, **options)
    count = ((1, s.grp), (s.G * s.K - 1, s.grpc), (s.feeders, s.afeed), (s.cols * s.K, s.drain), (s.p_w, s.wfeed), (s.p_out, s.merge),
             (s.p_out, s.writer))
    return [sum(n * u[-1] for n, u in count), *(p[-1] for p in s.platform)]


def platform_wires(bundles) -> list:
    """What the shell and its ends of so many memory ports take of each region's vertical wiring. Works on arrays."""
    return [PLATFORM_WIRE[s] + PLATFORM_WIRE_PER_BUNDLE * bundles * (s == HBM_SLR) for s in range(N_SLR)]


def least_wires(own, *platform, larger=max):
    """The share of wires_of() that no floorplan can go below, from wiring_of(): the wiring spread evenly over the regions, if the
    platform leaves room for that, and the platform's own wires over the boundaries. Works on arrays."""
    level = (own + sum(platform)) / N_SLR
    for x in platform:
        level = larger(level, x)
    return larger(level * (1 - ROUNDING) / (REGION_WIRE / WIRE_PEAK), max(PLATFORM_SLL) / SLL_PER_BOUNDARY)


def unroutable(fp: dict):
    """None, or what the design needs more of than the chip has."""
    over = {r: v for r, v in routing_of(fp).items() if v > 1}
    return ("its best floorplan needs more of a region than a design can use: " + ", ".join(f"{r} {v:.0%}" for r, v in over.items())) if over else None
