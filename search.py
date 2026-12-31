"""
THE SEARCH over a target's space (design_space.py): the design explore() would choose, without visiting every point.

It is exact. A target with structures() and grid() gives the resources of every point of a structure at once, and the time
each takes at best, so EVERY legal point has a score it can't beat, and nothing is left out because it looks bad. What is
saved is the work a point's score doesn't need: its floorplan, with the clock that follows from it, and FactorFlow's
mapping run. Points are taken best score first, and the search stops at the first score that is worse than that of the best
design built so far. A point beyond it cannot be the best. Structures that differ only in a parameter that saves a few resources (the
target's SAVES) have one such score together, and scores of their own only if a design that good could win.

Three passes, each split over worker processes:
  1. every structure's best score, over its points that are within the budget;
  2. the structures in that order: their points in score order, each built and mapped by FactorFlow. The best score found
     is shared, so every worker stops as early as it can. The best design, and any with the same score, is found whatever
     the number of workers and their order, and only those are kept, so the result doesn't depend on them;
  3. for the report: the best design of each of the next array sizes, the same way.
Every point that is built is compared with its grid: a target whose grid is wrong is refused.
"""
from __future__ import annotations

import itertools
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from design_space import OBJECTIVE, OBJECTIVES, TargetError, evaluate, explore, mapper_settings, rank, shares_of, target_params

MAX_WORKERS = 32          # processes, at most: the machine is shared
NICE = 10
GRID_TOLERANCE = 1e-6     # how far a point's score may be below its grid's: rounding
SLACK = 1 + 1e-5          # the window's margin on grid scores (their resources are rounded sums of floats)
PROBES = 1_024            # structures of which one design is built before pass 2: some seconds
RUNNER_UPS = 8            # array sizes in the report besides the chosen one
RUNNER_UP_TRIES = 300     # points of one array size built for the report


def default_workers() -> int:
    return max(1, min(MAX_WORKERS, len(os.sched_getaffinity(0))))


# ------------------------------------------------------------------ the worker's side
_W = {}         # what every task of a worker shares: set once, by _start


def _start(shared: dict, best):
    os.nice(NICE)
    _W.update(shared, best=best, memos={})


def _scores(q: dict, space: dict):
    """(grid, flat array of the best scores its points can have; infinite over the budget, how many are over it)."""
    g = _W["target"].grid(q, space, _W["workload"], _W["board"])
    return g, *_scores_of(g)


def _scores_of(g, free: tuple = None):
    """The scores of a grid's points, and how many are over the budget. free: resources that cost nothing here, nor do wires then, and the
    time is the least of any later value (_scan())."""
    import numpy as np
    w, share = _W, None
    for r, v in shares_of(g.resources, w["board"]).items():
        if r not in (free or ()):
            share = v if share is None else np.maximum(share, v)
    if free is None:
        share = np.maximum(share, getattr(g, "wires", 0))
    fits = np.ones((1,) * len(g.shape), bool)
    for r, limit in w["budget"].items():
        if r in g.resources and r not in (free or ()):
            fits = fits & (g.resources[r] <= limit)
    fits = np.broadcast_to(fits, g.shape)
    score = np.where(fits, OBJECTIVES[w["objective"]](g.time_ms if free is None else g.least_ms, share), np.inf)
    return score.ravel(), int((~fits).sum())


def _scan(space: dict) -> dict:
    """Pass 1 on a part of the space: the structures with their best scores, [(score, structure, None)], and the counts.

    A target can name a parameter that only saves a few resources (SAVES): a later value never makes a design faster than its grid's .least_ms.
    structures() gives the structures that differ only in this parameter one after the other. The first gets its own score. The others get one
    that none of them can beat, together, (score, the first structure, their values): that time, with those resources for nothing. The later
    passes look at them only if a design with that score could win, so their points are not in the counts."""
    out = {"structures": [], "points": 0, "over budget": 0}
    name, saved = getattr(_W["target"], "SAVES", (None, ()))
    for _, alike in itertools.groupby(_W["target"].structures(space, _W["workload"]), lambda q: [v for n, v in q.items() if n != name]):
        q, *later = alike
        g, score, over = _scores(q, space)
        out["points"] += g.points
        out["over budget"] += over
        for least, values in [(score, None)] + [(_scores_of(g, saved)[0], [x[name] for x in later])] * bool(later):
            if least.min() < float("inf"):
                out["structures"].append((float(least.min()), q, values))
    return out


def _best_first(q: dict, values, space: dict, limit):
    """(score on the grid, grid, index) of the points of an entry of _scan(), best first, as long as the score is at most limit()."""
    import numpy as np
    alike = [q] if values is None else [{**q, _W["target"].SAVES[0]: v} for v in values]
    grids = [_scores(x, space)[:2] for x in alike]
    starts, scores = np.cumsum([0] + [len(s) for _, s in grids]), np.concatenate([s for _, s in grids])
    near = np.flatnonzero(np.isfinite(scores) & (scores <= limit()))
    for i in near[np.argsort(scores[near], kind="stable")]:
        if scores[i] > limit():
            return
        k = int(np.searchsorted(starts, i, side="right")) - 1
        yield float(scores[i]), grids[k][0], int(i - starts[k])


def _check(g, i: int, least: float):
    """The point at index i of grid g, whose score is `least` at best: its entry (evaluate()), or the reason the board can't
    hold it."""
    import numpy as np
    w = _W
    e = evaluate(w["target"], g.point(i), w["workload"], w["board"], w["memos"], w["objective"])
    if isinstance(e, str):
        return e
    at_best = float(np.broadcast_to(g.time_ms, g.shape).flat[i])
    if e["time_ms"] < at_best * (1 - GRID_TOLERANCE):
        raise TargetError(f"{e['key']}: the target's grid says {at_best!r} ms at best, its build() and FactorFlow {e['time_ms']!r}")
    if e["score"] < least * (1 - GRID_TOLERANCE):
        raise TargetError(f"{e['key']}: the target's grid says its score is {least!r} at best, its build() and FactorFlow {e['score']!r}")
    grid = {r: float(np.broadcast_to(v, g.shape).flat[i]) for r, v in g.resources.items()}
    if grid != {r: e["resources"][r] for r in grid}:
        raise TargetError(f"{e['key']}: the target's grid says it needs {grid}, its build() {e['resources']}")
    e.pop("reused")
    return e


def _probe(entry: tuple, space: dict):
    """The design of an entry with the best score on the grid: what it really scores is a first bound for pass 2."""
    best = _W["best"]
    for s, g, i in _best_first(*entry[1:], space, lambda: best.value):
        r = _check(g, i, s)
        if not isinstance(r, str):
            with best.get_lock():
                best.value = min(best.value, r["score"])
        return


def _refine(entry: tuple, space: dict) -> dict:
    """Pass 2 on one entry: its designs that can be as good as the best one known so far."""
    best, found, refused = _W["best"], [], []
    for s, g, i in _best_first(*entry[1:], space, lambda: best.value * SLACK):
        r = _check(g, i, s)
        if isinstance(r, str):
            refused.append((s, r))
            continue
        found.append(r)
        with best.get_lock():
            best.value = min(best.value, r["score"])
    return {"found": found, "refused": refused}


def _best_of(structures: list, space: dict) -> dict:
    """Pass 3 on one array size: its best design (None if there is none), whether it is certain ("settled"; if not, it is
    the best of the RUNNER_UP_TRIES points with the best scores on the grid), and the refusals, [(score, reason)]."""
    best, refused, tries = None, [], 0

    def limit():
        return best["score"] * SLACK if best else float("inf")
    for least, *entry in structures:
        if least > limit():
            break
        for s, g, i in _best_first(*entry, space, limit):
            if tries == RUNNER_UP_TRIES:
                return {"best": best, "refused": refused, "settled": False}
            tries += 1
            r = _check(g, i, s)
            if isinstance(r, str):
                refused.append((s, r))
            elif best is None or (r["score"], r["key"]) < (best["score"], best["key"]):
                best = r
    return {"best": best, "refused": refused, "settled": True}


def _count(refused: list, limit: float = float("inf")) -> dict:
    """{reason: how many of the refusals [(score, reason)] have a score up to limit}."""
    why = {}
    for s, r in refused:
        if s <= limit:
            why[r] = why.get(r, 0) + 1
    return dict(sorted(why.items()))


def _tied(ranked: list) -> list:
    return [e for e in ranked if round(e["score"], 9) == round(ranked[0]["score"], 9)]


# ------------------------------------------------------------------ the search
def search(target, workload: dict, board, budget: dict, space: dict = None, objective: str = OBJECTIVE, workers: int = None,
           log=lambda *a: None) -> dict:
    """{"ranking": the best design, and behind it any with the same score (rank()), "counts",
    "excluded": {status: {why: count}}, "arrays": the best design of each array size}. Empty ranking: nothing can be
    chosen. `workers` changes the time it takes, never the result."""
    space = space or target_params(target, workload)
    if not (hasattr(target, "structures") and hasattr(target, "grid")):
        out = explore(target, workload, board, budget, space, objective)
        out["ranking"] = _tied(out["ranking"])
        return dict(out, arrays=[])
    workers = workers or default_workers()
    ctx = multiprocessing.get_context("fork")
    best = ctx.Value("d", float("inf"))
    shared = dict(target=target, workload=workload, board=board, budget=budget, objective=objective)
    sizes = (target.arrays(space, workload) if hasattr(target, "arrays") else
             [dict(zip(target.ARRAY, v)) for v in itertools.product(*(space[n] for n in target.ARRAY))])

    def size_of(q):
        return tuple(q[n] for n in target.ARRAY)

    with mapper_settings(), ProcessPoolExecutor(workers, ctx, _start, (shared, best)) as pool:
        # ---- 1. the best score of every structure
        parts = list(pool.map(_scan, [{**space, **{n: [v] for n, v in s.items()}} for s in sizes]))
        structures = [x for part in parts for x in part["structures"]]
        structures.sort(key=lambda x: x[0])                 # stable: equal scores keep the space's order
        counts = {"points": sum(x["points"] for x in parts), "structures": sum(values is None for _, _, values in structures),
                  "structures with less memory": sum(len(values or ()) for _, _, values in structures)}
        excluded = {"over budget": sum(x["over budget"] for x in parts)}
        log(f"  {counts['points']:,} legal points in {counts['structures']:,} structures, and those of {counts['structures with less memory']:,} that save memory")
        # ---- 2. best structures first, until the next one is worse than the best design. One design of each comes first: a
        # good one is then known from the start, and far fewer are built. It changes the time only
        list(pool.map(_probe, structures[:PROBES], itertools.repeat(space), chunksize=8))
        found, refused, running, todo = [], {}, {}, iter(structures)
        nxt = next(todo, None)
        while nxt is not None or running:
            while nxt is not None and len(running) < 2 * workers and nxt[0] <= best.value * SLACK:
                running[pool.submit(_refine, nxt, space)] = size_of(nxt[1])
                nxt = next(todo, None)
            if not running:
                break
            for f in wait(running, return_when=FIRST_COMPLETED).done:
                r, size = f.result(), running.pop(f)
                found += r["found"]
                refused.setdefault(size, []).extend(r["refused"])
        ranking = _tied(rank(found))
        limit = ranking[0]["score"] if ranking else float("inf")
        excluded["refused with a better score"] = _count([x for r in refused.values() for x in r], limit)
        # ---- 3. the best design of the other array sizes, for the report
        by_size = {}
        for x in structures:
            by_size.setdefault(size_of(x[1]), []).append(x)
        near = {}                                           # the chosen size: pass 2 found its best
        for e in sorted(ranking, key=lambda e: (e["score"], e["key"])):
            size = size_of(e["params"])
            near.setdefault(size, {"best": e, "refused": refused.get(size, []), "settled": True})
        far = [s for s in by_size if s not in near][:RUNNER_UPS] if ranking else []
        near.update(zip(far, pool.map(_best_of, [by_size[s] for s in far], itertools.repeat(space))))
        arrays = [{"array": dict(zip(target.ARRAY, s)), "best": r["best"], "settled": r["settled"],
                   "refused": _count(r["refused"], r["best"]["score"] if r["best"] else float("inf"))} for s, r in near.items()]
    return {"ranking": ranking, "counts": counts, "excluded": excluded, "arrays": arrays}
