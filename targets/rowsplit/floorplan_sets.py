"""The floorplan of a kernel with several sets of compute groups (m_groups > 1): what floorplan.py counts, for a state that names
every group.

The groups with the same part of the reduction share a feeder and those of one set share their drains, and the two pull in
different directions. So a STATE is one row of regions and counts: a[g], the region of activation feeder g; r[g][k], that of its
group in set k; Y[k][s], the drains of set k in region s; F, m and w, the regions of the weight feeders, the merges and the
writers. Weight feeder f feeds the groups f*gf ... in the order g*K + k, merge j joins the drains j*dm ... in the order
k*cols + c, the drains of a set being numbered by region. costs() counts any number of rows at once.

A feeder drives the same data into the FIFOs of all its groups: one net, which crosses a boundary once however many of them lie
beyond it, and leaves the feeder once. The control wires of each FIFO are its own. With registers at the boundaries that is so only where
one end sends the words to all the groups (narrow_pixels), which then share the registers: other links have each its own.
"""
from __future__ import annotations

import itertools

import numpy as np

from boards.alveo_u55c import HBM_SLR, N_SLR, PLATFORM_SLL, REGION_ROWS, SLL_PER_BOUNDARY
from targets.rowsplit.floorplan import AXI_WIRES, HANDSHAKE, REGIONS, Shape, compositions
from targets.rowsplit.hardware import AFEED_PACK

SPLITS = 24                    # the starts deal the groups over the regions in as many equal parts, or one by one if they are fewer
CLIMBS = 4                     # the starts that are improved step by step
# where the feeder of a region's groups sits: beside them, or further down, towards the HBM
DOWN = ((0, 1, 2), (0, 1, 1), (0, 1, 0), (0, 0, 2), (0, 0, 1), (0, 0, 0))


class Sets(Shape):
    """A Shape whose states name every group."""

    def __init__(self, *shape, **options):
        super().__init__(*shape, **options)
        sizes = (self.G, self.G * self.K, self.K * N_SLR, self.p_w, self.p_out, self.p_out)
        ends = [0, *itertools.accumulate(sizes)]
        self.at = [slice(i, j) for i, j in zip(ends, ends[1:])]             # a, r, Y, F, m, w in a row
        self.units, self.sites = [np.array(u, float) for u in (self.grp, self.afeed, self.drain, self.wfeed, self.merge, self.writer)], \
            np.array(self.capacity, float)
        self.fixed = np.array(self.platform, float)

    def parts(self, V) -> tuple:
        """The rows V as a [row][g], r [row][g][k], Y [row][k][s], F, m, w [row][...]."""
        a, r, Y, F, m, w = (V[:, s] for s in self.at)
        return a, r.reshape(-1, self.G, self.K), Y.reshape(-1, self.K, N_SLR), F, m, w

    # ---- the cost of states
    def drains(self, Y):
        """The region of every drain, [row][k*cols + c]: those of a set are numbered by region."""
        c = np.arange(self.cols)
        return sum((c >= Y[:, :, :s].sum(2)[:, :, None]).astype(np.int8) for s in range(1, N_SLR)).reshape(len(Y), -1)

    def between(self, parts, joined, lo, hi):
        """[row]: the bits that run between the regions below lo and those from hi on."""
        (a, r, Y, F, m, w), fed = parts, parts[1].reshape(len(joined), self.p_w, self.gf)
        def below(z): return z < lo
        def above(z): return z >= hi
        def apart(x, n):            # the ends [row][i][...] on the other side of the module x[row][i] they are linked to
            return (below(x) * above(n).sum(2) + above(x) * below(n).sum(2)).sum(1)
        v = (self.link + HANDSHAKE) * (below(r).sum(1) * Y[:, :, hi:].sum(2) + above(r).sum(1) * Y[:, :, :lo].sum(2)).sum(1)
        v = v + (HANDSHAKE if self.one_way else self.word + HANDSHAKE) * apart(a, r)
        if self.one_way:
            v = v + self.word * (below(a) & above(r).any(2) | above(a) & below(r).any(2)).sum(1)
        v = v + (self.beat + HANDSHAKE) * apart(F, fed) + (self.out + HANDSHAKE) * apart(m, w[:, :, None]) + (self.part + HANDSHAKE) * apart(m, joined)
        far = above if below(HBM_SLR) else below if above(HBM_SLR) else np.zeros_like
        return v + self.input_wires * self.masters * far(a).sum(1) + AXI_WIRES["read"] * far(F).sum(1) + AXI_WIRES["write"] * far(w).sum(1)

    def costs(self, V) -> tuple:
        """([row][region][its share of every one of RESOURCES], [row][boundary][its share]) of the rows V."""
        a, r, Y, F, m, w = parts = self.parts(V)
        def count(z): return np.stack([(z == s).reshape(len(V), -1).sum(1) for s in REGIONS], 1)
        used = sum(n[:, :, None] * u for n, u in zip((count(r), count(a), Y.sum(1), count(F), count(m), count(w)), self.units)) + self.fixed
        joined = self.drains(Y).reshape(len(V), self.p_out, self.dm)
        over = [self.between(parts, joined, b + 1, b + 1) for b in range(N_SLR - 1)]
        for s in REGIONS:                                    # the ends in region s whose other end is in another one
            used[:, s, -1] += self.away * sum(over[max(s - 1, 0):s + 1])
        for s in range(1, N_SLR - 1):                        # what passes through a region, counted as two ends above
            used[:, s, -1] += (REGION_ROWS - 2 * self.away) * self.between(parts, joined, s, s + 1)
        return used / self.sites, np.stack([v + PLATFORM_SLL[b] for b, v in enumerate(over)], 1) / SLL_PER_BOUNDARY

    def scores(self, V):
        """[row]: Shape.score() of each as one number, its three parts one after the other."""
        fill, cross = self.costs(V)
        every = np.concatenate((fill.max(2), cross), 1)
        parts = np.maximum(every.max(1), 1), np.concatenate((fill[..., -1], cross), 1).max(1), every.sum(1)
        over, wires, total = (np.round(np.minimum(x, 99) * 1e4).astype(np.int64) for x in parts)
        return (over * 10 ** 6 + wires) * 10 ** 6 + total

    def shares(self, state) -> tuple:
        fill, cross = self.costs(np.array([state]))
        return fill[0].tolist(), cross[0].tolist()

    # ---- the search
    def starts(self):
        """The best row of every way to deal the groups to the regions in the order of the sets or of the feeders, with the drains
        together, or each set's where its groups are, for each way to put the feeders: one row for each order and way."""
        N, one, rows = self.G * self.K, np.eye(N_SLR, dtype=int), []
        parts = min(N, SPLITS)
        X = np.array(compositions(parts)) * N // parts
        first, second = X[:, 0], N - np.array(compositions(parts))[:, 2] * N // parts
        u = np.arange(N)
        for by_set in (False, True):
            r = (u >= first[:, None]).astype(int) + (u >= second[:, None])
            r = r.reshape(-1, self.K, self.G).transpose(0, 2, 1) if by_set else r.reshape(-1, self.G, self.K)
            n = np.stack([(r == s).sum(1) for s in REGIONS], 2)                   # [row][k][s]: a set's groups in each region
            homes = [np.broadcast_to(s, n.shape[:2]) for s in REGIONS] + [n.argmax(2)]
            middle = np.sort(r, 2)[:, :, (self.K - 1) // 2]                       # the group a feeder follows
            rows += [(np.array(down)[middle], r, self.cols * one[h]) for down in DOWN for h in homes]
        V = self.row(*map(np.concatenate, zip(*rows)))                            # all at once: one call is what takes time
        ways = V.reshape(2 * len(DOWN), -1, V.shape[1])
        return ways[np.arange(len(ways)), self.scores(V).reshape(len(ways), -1).argmin(1)]

    def row(self, a, r, Y):
        """The rows with the weight feeders, the merges and the writers where most of what they are linked to is."""
        def home(z): return np.stack([(z == s).sum(2) for s in REGIONS], 2).argmax(2)
        n = len(a)
        m = home(self.drains(Y).reshape(n, self.p_out, self.dm))
        F = np.full((n, self.p_w), HBM_SLR) if self.loaders else home(r.reshape(n, self.p_w, self.gf))
        return np.concatenate((a, r.reshape(n, -1), Y.reshape(n, -1), F, m,
                               np.full((n, self.p_out), HBM_SLR)), 1)

    def moves(self, state):
        """The rows one step away: a module elsewhere, a feeder with all its groups, a set's drains, or two groups that change
        places."""
        v, out = np.array(state), []
        a, r, Y, F, m, w = self.at

        def put(columns, values):
            """One row for each entry of columns, whose columns get the values."""
            V = np.repeat(v[None], len(columns), 0)
            np.put_along_axis(V, np.array(columns), np.array(values), 1)
            out.append(V[(V != v).any(1)])
        alone = [i for s in ((a, r, m) if self.loaders else (a, r, F, m, w)) for i in range(s.start, s.stop)]
        put([[i] for i in alone for _ in REGIONS], [[t] for _ in alone for t in REGIONS])
        rows = [[g, *range(r.start + g * self.K, r.start + (g + 1) * self.K)] for g in range(self.G)]
        put([c for c in rows for _ in REGIONS], [[t] * (self.K + 1) for _ in rows for t in REGIONS])
        for k, s, t in itertools.product(range(self.K), REGIONS, REGIONS):
            i, j = Y.start + k * N_SLR + s, Y.start + k * N_SLR + t
            if s != t and v[i]:
                put([[i, j]] * 2, [[v[i] - n, v[j] + n] for n in (1, v[i])])
        i, j = np.triu_indices(r.stop - r.start, 1)
        i, j = (x[v[r][i] != v[r][j]] + r.start for x in (i, j))
        if len(i):
            put(np.stack((i, j), 1), np.stack((v[j], v[i]), 1))
        return np.concatenate(out)

    def best(self) -> tuple:
        """The best of the starts, each moved one step at a time as long as that helps."""
        V = self.starts()
        S = self.scores(V)
        found = []
        for i in np.unique(S, return_index=True)[1][:CLIMBS]:
            v, score = V[i], S[i]
            while True:
                near = self.moves(v)
                s = self.scores(near)
                j = int(np.argmin(s))
                if s[j] >= score:
                    break
                v, score = near[j], s[j]
            found.append((score, len(found), v))
        return tuple(int(x) for x in min(found, key=lambda x: x[:2])[2])

    # ---- the floorplan as the rest of FactorFlow uses it
    def cut_bits(self, state) -> int:
        """The most link bits that enter one drain from other regions."""
        _, r, Y, *_ = self.parts(np.array([state]))
        return int(self.link * max((self.G - (r[0, :, k] == s).sum()) for k in range(self.K) for s in REGIONS if Y[0, k, s]))

    def regions(self, state) -> dict:
        """{module instance: its region}."""
        a, r, Y, F, m, w = self.parts(np.array([state]))
        def named(kind, z): return {f"{kind}{i}" if len(z) > 1 or kind not in ("wfeed", "wload", "merge", "writer") else kind: int(s) for i, s in enumerate(z)}
        ports = {f"aload{g}_{i}": HBM_SLR for g in range(self.G * self.loaders) for i in range(self.masters)}
        return {**ports, **named("afeed", a[0]), **named("grp", r[0].ravel()), **named("wpace", r[0].ravel()), **named("drain", self.drains(Y)[0]),
                **named("wfeed", F[0]), **named("wload", F[0]), **named("merge", m[0]), **named("writer", w[0])}
