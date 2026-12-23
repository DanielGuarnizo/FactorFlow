"""
THE SEARCH over a target's space (design_space.py): the design explore() would choose, without visiting every point.

It is exact. A target with structures() and grid() gives the time and the resources of every point of a structure at
once, so the score of EVERY legal point is computed, and nothing is left out because it looks bad. What is saved is
the work a point's score doesn't need: its evidence (the floorplan search is most of it) and FactorFlow's mapping run.
Points are taken best score first, and the search stops at the first score beyond the tie window of the best design
found to be buildable. A point beyond it cannot be the best, nor equal to the best, whatever its evidence says.

Three passes, each split over worker processes:
  1. every structure's best score, over its points that are within the budget;
  2. the structures in that order: their points in score order, each checked for evidence, and each buildable one
     built and mapped by FactorFlow. The best score found is shared, so every worker stops as early as it can. Every
     buildable design within the window of the best one is found whatever the number of workers and their order, and
     only those are kept, so the result doesn't depend on them;
  3. for the report: the best design of each of the next array sizes, the same way.
FactorFlow's latency of every mapped point is compared with the grid's time: a target whose grid is not exact is refused.
"""
from __future__ import annotations

import itertools
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from design_space import (OBJECTIVE, OBJECTIVES, TargetError, evaluate, evidence_of, explore, mapper_settings, objective_of,
                          over_budget, rank, refusal, shares_of, target_params)

MAX_WORKERS = 32          # processes, at most: the machine is shared
NICE = 10
GRID_TOLERANCE = 1e-6     # relative difference of a grid's time and FactorFlow's
SLACK = 1 + 1e-5          # the window's margin on grid scores (their resources are rounded sums of floats)
RUNNER_UPS = 8            # array sizes in the report besides the chosen one
RUNNER_UP_TRIES = 1_000   # points of one array size checked for the report before giving up


def default_workers() -> int:
    return max(1, min(MAX_WORKERS, len(os.sched_getaffinity(0))))


# ------------------------------------------------------------------ the worker's side
_W = {}         # what every task of a worker shares: set once, by _start


def _start(shared: dict, best):
    os.nice(NICE)
    _W.update(shared, best=best, memos={})


def _scores(q: dict, space: dict):
    """(grid, flat array of scores; infinite where a point is over the budget or fails without a floorplan)."""
    import numpy as np
    w = _W
    g = w["target"].grid(q, space, w["workload"], w["board"], w["evidence_min"] == "failed")
    if not all(g.shape):
        return g, np.empty(0), 0
    share = None
    for v in shares_of(g.resources, w["board"]).values():
        share = v if share is None else np.maximum(share, v)
    fits = np.ones((1,) * len(g.shape), bool)
    for r, limit in w["budget"].items():
        if r in g.resources:
            fits = fits & (g.resources[r] <= limit)
    score = np.where(fits & g.ok, OBJECTIVES[w["objective"]][0](g.time_ms, share), np.inf)
    over = int(np.size(score) and (~np.broadcast_to(fits, g.shape)).sum())
    return g, np.broadcast_to(score, g.shape).ravel(), over


def _scan(space: dict) -> dict:
    """Pass 1 on a part of the space: each structure's best score, and the counts."""
    out = {"structures": [], "points": 0, "over budget": 0, "failed": {}}
    for q in _W["target"].structures(space, _W["workload"]):
        g, score, over = _scores(q, space)
        out["points"] += g.points
        out["over budget"] += over
        for why, n in g.failed.items():
            out["failed"][why] = out["failed"].get(why, 0) + n
        low = float(score.min()) if score.size else float("inf")
        if low < float("inf"):
            out["structures"].append((low, q))
    return out


def _check(g, i: int, score: float):
    """The point at index i of grid g: its entry (evaluate()) if it can be chosen, else the reason it cannot."""
    w = _W
    p = g.point(i)
    ev = evidence_of(w["target"], p, w["workload"], w["board"])
    no = refusal(ev, w["evidence_min"])
    if no:
        return no[1]
    e = evaluate(w["target"], p, w["workload"], w["board"], w["memos"], w["objective"], ev)
    if abs(e["score"] / score - 1) > GRID_TOLERANCE:
        raise TargetError(f"{e['key']}: the target's grid says {score!r}, its build() and FactorFlow {e['score']!r}")
    if over_budget(e["resources"], w["budget"]):
        raise TargetError(f"{e['key']}: over the budget, but its grid says it fits")
    e.pop("reused")
    return e


def _refine(q: dict, space: dict) -> dict:
    """Pass 2 on one structure: its buildable points within the window of the best score known so far."""
    import numpy as np
    w, tie = _W, 1 + OBJECTIVES[_W["objective"]][1]
    g, score, _ = _scores(q, space)
    found, refused = [], []
    for i in np.argsort(score, kind="stable"):
        s = float(score[i])
        if s > w["best"].value * tie * SLACK:
            break
        r = _check(g, i, s)
        if isinstance(r, str):
            refused.append((s, r))
            continue
        found.append(r)
        with w["best"].get_lock():
            w["best"].value = min(w["best"].value, r["score"])
    return {"found": found, "refused": refused}


def _best_of(structures: list, space: dict, above: float) -> dict:
    """Pass 3 on one array size whose points up to the score `above` were all refused in pass 2: its best buildable
    design (None if there is none, or if RUNNER_UP_TRIES points were checked before it was certain: not "settled"), and
    the refusals, [(score, reason)]."""
    import numpy as np
    best, refused, tries = None, [], 0
    for low, q in structures:
        if best is not None and low > best["score"] * SLACK:
            break
        g, score, _ = _scores(q, space)
        for i in np.argsort(score, kind="stable"):
            s = float(score[i])
            if s <= above * SLACK:
                continue
            if s == float("inf") or (best is not None and s > best["score"] * SLACK):
                break
            if tries == RUNNER_UP_TRIES:
                return {"best": None, "refused": refused, "settled": False}
            tries += 1
            r = _check(g, i, s)
            if isinstance(r, str):
                refused.append((s, r))
            elif best is None or rank([best, r], _W["objective"])[0] is r:
                best = r
    return {"best": best, "refused": refused, "settled": True}


def _count(refused: list, limit: float = float("inf")) -> dict:
    """{reason: how many of the refusals [(score, reason)] have a score up to limit}."""
    why = {}
    for s, r in refused:
        if s <= limit:
            why[r] = why.get(r, 0) + 1
    return dict(sorted(why.items()))


# ------------------------------------------------------------------ the search
def search(target, workload: dict, board, budget: dict, evidence_min: str = "unproven", space: dict = None,
           objective: str = OBJECTIVE, workers: int = None, log=lambda *a: None) -> dict:
    """{"ranking": the buildable designs within the tie window of the best, best first (rank()), "counts",
    "excluded": {status: {why: count}}, "arrays": the best design of each array size}. Empty ranking: nothing can be
    chosen. `workers` changes the time it takes, never the result."""
    space = space or target_params(target, workload)
    if not (hasattr(target, "structures") and hasattr(target, "grid")):
        out = explore(target, workload, board, budget, evidence_min, space, objective)
        out["ranking"] = [e for e in out["ranking"] if e["equal"]]
        return dict(out, arrays=[])
    workers = workers or default_workers()
    tie = 1 + OBJECTIVES[objective][1]
    ctx = multiprocessing.get_context("fork")
    best = ctx.Value("d", float("inf"))
    shared = dict(target=target, workload=workload, board=board, budget=budget, evidence_min=evidence_min,
                  objective=objective)
    sizes = [dict(zip(target.ARRAY, v)) for v in itertools.product(*(space[n] for n in target.ARRAY))]

    def size_of(q):
        return tuple(q[n] for n in target.ARRAY)

    with mapper_settings(), ProcessPoolExecutor(workers, ctx, _start, (shared, best)) as pool:
        # ---- 1. the best score of every structure
        parts = list(pool.map(_scan, [{**space, **{n: [v] for n, v in s.items()}} for s in sizes]))
        structures = [x for part in parts for x in part["structures"]]
        structures.sort(key=lambda x: x[0])                 # stable: equal scores keep the space's order
        counts = {"points": sum(x["points"] for x in parts), "structures": len(structures)}
        excluded = {"over budget": sum(x["over budget"] for x in parts), "failed": {}}
        for part in parts:
            for why, n in part["failed"].items():
                excluded["failed"][why] = excluded["failed"].get(why, 0) + n
        log(f"  {counts['points']:,} legal points in {counts['structures']:,} structures")
        # ---- 2. best structures first, until the next one is beyond the window
        found, refused, running, todo = [], {}, {}, iter(structures)
        nxt = next(todo, None)
        while nxt is not None or running:
            while nxt is not None and len(running) < 2 * workers and nxt[0] <= best.value * tie * SLACK:
                running[pool.submit(_refine, nxt[1], space)] = size_of(nxt[1])
                nxt = next(todo, None)
            if not running:
                break
            for f in wait(running, return_when=FIRST_COMPLETED).done:
                r, size = f.result(), running.pop(f)
                found += r["found"]
                refused.setdefault(size, []).extend(r["refused"])
        ranking = [e for e in rank(found, objective) if e["equal"]]
        limit = min((e["score"] for e in ranking), default=float("inf")) * tie
        excluded["refused within the window"] = _count([x for r in refused.values() for x in r], limit)
        counts["equal designs"] = len(ranking)
        log(f"  {len(ranking):,} buildable designs count as equal to the best")
        # ---- 3. the best design of the other array sizes, for the report
        by_size = {}
        for low, q in structures:
            by_size.setdefault(size_of(q), []).append((low, q))
        near = {}                                           # the sizes with an equal design: pass 2 found their best
        for e in sorted(ranking, key=lambda e: (e["score"], e["key"])):
            near.setdefault(size_of(e["params"]), {"best": e, "refused": [], "settled": True})
        far = [s for s in by_size if s not in near][:RUNNER_UPS] if ranking else []
        near.update(zip(far, pool.map(_best_of, [by_size[s] for s in far], itertools.repeat(space), itertools.repeat(limit))))
        arrays = []
        for s, r in near.items():
            tried = [x for x in refused.get(s, []) if x[0] <= limit] + r["refused"]
            arrays.append({"array": dict(zip(target.ARRAY, s)), "best": r["best"], "settled": r["settled"],
                           "refused": _count(tried, r["best"]["score"] if r["best"] else float("inf"))})
    return {"ranking": ranking, "counts": counts, "excluded": excluded, "arrays": arrays}
