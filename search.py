"""
THE SEARCH over a target's space (design_space.py): the design explore() would choose, and the best one of each of the next best array sizes, without visiting every point.

It is exact: nothing is left out because it looks bad, only what a bound shows that it can't win. Each is closer than the one before and more work: what no design of an
array size beats (the target's least_of_size()), none of a family of structures and then none of one structure (least()), the score of a point on the grid of its
structure, with its resources and the time it takes at best (grid()), the same with the wires that it takes wherever its modules sit (the grid's wires_at()), and what it really scores: its
floorplan, the clock that follows from it, and FactorFlow's mapping run.

The search of ONE ARRAY SIZE always opens what has the best bound so far: a family gives its structures, a structure its points, and a point is built. It ends when the best design
built comes before everything that is left. Of those with the same score (many, where the memory ports are the largest share) the one that uses the least of all resources together is
the best (design_space.order_of()).

The sizes are searched in the order of their bounds, each by one of the worker processes, in two rounds (behind one design of each of a few sizes, so that a good one is soon known):
  1. until the next size can't have a design as good as the best one known. The workers share it, so each stops as early as it can;
  2. for the report: until the next one can't be among the RUNNER_UPS best sizes after the chosen one. What the first round has shown of a size is its bound now.
What comes before the designs in the result is always looked at, whatever the number of workers and their order, and only those are kept, so the result doesn't depend on them.
Every point that is built is compared with its grid, and every bound with the next closer ones: a target where they are wrong is refused.
"""
from __future__ import annotations

import functools
import heapq
import itertools
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from design_space import OBJECTIVE, OBJECTIVES, TargetError, evaluate, explore, mapper_settings, order_of, rank, shares_of, target_params

MAX_WORKERS = 32          # processes, at most: the machine is shared
NICE = 10
GRID_TOLERANCE = 1e-6     # how far what a point really takes may be below its grid's: rounding
SLACK = 1 + 1e-5          # the margin on bounds and on the scores of a grid (resources are rounded sums of floats)
SCOUTS, SCOUT_TRIES, SCOUT_LOOKS = (32, 128), 4, 100        # array sizes of which one design is built before each round, how many are tried for it, and looked at
RUNNER_UPS = 8            # array sizes in the report besides the chosen one
RUNNER_UP_TRIES = 300     # designs built for one of them that can't be as good as the chosen one
NEVER = float("inf")
NONE = NEVER, NEVER       # the order_of() of no design


def default_workers() -> int:
    return max(1, min(MAX_WORKERS, len(os.sched_getaffinity(0))))


# ------------------------------------------------------------------ the worker's side
_W = {}         # what every task of a worker shares: set once, by _start


def _start(shared: dict, limit):
    os.nice(NICE)
    _W.update(shared, limit=limit, memos={})


def _behind(score: float, used: float, limit: tuple) -> bool:
    """Whether a point that scores at best `score` and uses `used` of all the resources together comes after a design whose order_of() is `limit`."""
    return score > limit[0] * SLACK or round(score, 9) > limit[0] - 1e-10 and used > limit[1] + 1e-9


def _bound(pairs: list) -> float:
    """A score that nothing beats which is as slow as one of these [(ms, resources)] or slower, and takes no less."""
    return min((float(OBJECTIVES[_W["objective"]](ms, max(shares_of(needs, _W["board"]).values()))) for ms, needs in pairs), default=NEVER) / SLACK


def _target() -> tuple:
    return _W["target"], (_W["space"], _W["workload"], _W["board"])


def _outlook(size: dict) -> float:
    """What no design of an array size beats."""
    target, args = _target()
    return _bound(target.least_of_size(size, *args))


def _structures(families: list, least: float, limit):
    """(what none of its designs beats, structure) for the structures of some families, best first. Closer bounds are asked for only where the order depends on them, and not for what comes
    after limit(): that gives (what none of the others' designs beats, None). least: a bound for all of them."""
    (target, args), serial, heap = _target(), itertools.count(), []

    def closer(bounds, pairs, q, cuts, more):        # the bounds of the structures q with these cuts, one for all or one for each; the next ones are as close at least
        new = [_bound(x) for x in pairs]
        bounds = bounds * (len(new) // len(bounds))
        if any(x * SLACK < b for x, b in zip(new, bounds)):
            raise TargetError(f"the target says that no design like {q} is better than {max(bounds)!r}, and then than {min(new)!r}")
        heapq.heappush(heap, (min(new), next(serial), new, q, cuts, more))
    for q, cuts in families:
        more = target.least((q, cuts), *args)
        closer([least], next(more), q, cuts, more)
    while heap and heap[0][0] < NEVER:
        if heap[0][0] > limit()[0]:
            yield heap[0][0], None
            continue
        bound, _, bounds, q, cuts, more = heapq.heappop(heap)
        if cuts is None:
            yield bound, q
        elif pairs := next(more, None):
            closer(bounds, pairs, q, cuts, more)
        else:
            for cut, b in zip(cuts, bounds * (len(cuts) // len(bounds))):
                heapq.heappush(heap, (b, next(serial), [b], {**q, **cut}, None, None))


def _points(q: dict, bound: float, limit: tuple) -> tuple:
    """(grid of structure q, its points that are within the budget and don't come after `limit`: [(score, resources used together, index)], best first)."""
    import numpy as np
    target, args = _target()
    g = target.grid(q, *args)
    shares = shares_of(g.resources, _W["board"])
    fits = functools.reduce(np.logical_and, (g.resources[r] <= v for r, v in _W["budget"].items() if r in g.resources), np.ones((1,) * len(g.shape), bool))
    share = np.maximum(functools.reduce(np.maximum, shares.values()), getattr(g, "wires", 0))
    score = np.broadcast_to(np.where(fits, OBJECTIVES[_W["objective"]](g.time_ms, share), np.inf), g.shape).ravel()
    if score.size and score.min() < bound:
        raise TargetError(f"the target says that no design of {q} is better than {bound!r}, its grid {score.min()!r}")
    near = np.flatnonzero(np.isfinite(score) & (score <= limit[0] * SLACK))
    used = np.broadcast_to(sum(shares.values()), g.shape).ravel()[near]
    return g, ((float(score[near[i]]), float(used[i]), int(near[i])) for i in np.lexsort((used, np.round(score[near], 9))))


def _with_wires(g, i: int, score: float) -> float:
    """What the point at index i of grid g, whose score is `score` there, scores at best with its wires: infinite if no floorplan fits."""
    import numpy as np
    wires = g.wires_at(i) if hasattr(g, "wires_at") else 0.0
    return max(score, float(OBJECTIVES[_W["objective"]](float(np.broadcast_to(g.time_ms, g.shape).flat[i]), wires)) / SLACK) if wires < 1 else NEVER


def _designs(families: list, least: float, limit, refused: list):
    """(a score that it doesn't beat, resources used together, grid, index) of the points of some families (_structures()), best first, until all that are left come after limit(): then the score that none of
    them beats, and no grid. Those whose wires fit in no floorplan go to `refused`: (score, resources used together, reason)."""
    heap, serial, structures = [], itertools.count(), _structures(families, least, limit)
    bound, q = next(structures, NONE)
    while heap or bound < NEVER:
        if heap and heap[0][0] < bound:
            score, used, _, g, i, points = heapq.heappop(heap)
            if _behind(score, used, limit()):
                yield score, used, None, None
                return
            if points is None:
                yield score, used, g, i
                continue
            closer = _with_wires(g, i, score)
            if closer < NEVER:
                heapq.heappush(heap, (round(closer, 9), used, next(serial), g, i, None))
            else:
                refused.append((score, used, "no floorplan of it fits the chip"))
        elif bound > limit()[0]:
            break
        elif q is None:                # the limit has been raised since
            bound, q = next(structures, NONE)
            continue
        else:
            g, points = _points(q, bound, limit())
            bound, q = next(structures, NONE)
        if p := next(points, None):
            heapq.heappush(heap, (round(p[0], 9), p[1], next(serial), g, p[2], points))
    yield bound, NEVER, None, None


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


def _tied(entries: list) -> list:
    """The best of the entries, and those that are as good and use as much."""
    ranked = rank(entries)
    return [e for e in ranked if order_of(e) == order_of(ranked[0])]


def _families(size: dict) -> list:
    return list(_W["target"].families({**_W["space"], **{n: [v] for n, v in size.items()}}, _W["workload"]))


def _lower(best: tuple) -> None:
    """The limit that the workers share, if it comes after the order_of() of a design that one of them has found."""
    with _W["limit"].get_lock():
        _W["limit"][:] = min(tuple(_W["limit"]), best)


def _scout(size: dict, lower: bool = True) -> tuple:
    """The order_of() of one design of an array size, which lowers the limit: of the few that are the best by their bounds, the first that can be built. NONE if there is none."""
    refused = []
    for score, _, g, i in itertools.islice(_designs(_families(size), _outlook(size), lambda: tuple(_W["limit"]) if len(refused) < SCOUT_LOOKS else (-NEVER, 0), refused), SCOUT_TRIES):
        if g is not None and not isinstance(r := _check(g, i, score), str):
            if lower:
                _lower(order_of(r))
            return order_of(r)
    return NONE


def _best_of(size: dict, chosen: tuple = None, known: bool = False) -> dict:
    """An array size's best design, and any that is as good and uses as much ("best"), unless they come after the limit that the workers share; the refusals ("refused"), [(score, used, reason)];
    how many structures it has ("structures"); whether the best is certain ("settled"); and a score that none of its designs beats ("least"). chosen: in the second round,
    the order_of() of the design that the search chooses, and after RUNNER_UP_TRIES designs the worker gives up, unless it is known that one can be built. In the first round the
    workers look for the best of all, and every design that is found lowers the limit."""
    families, tries, best = _families(size), 0, NONE
    out = {"best": [], "refused": [], "structures": sum(len(cuts) for _, cuts in families), "settled": True}

    def limit():
        return min(best, tuple(_W["limit"]))
    for score, used, g, i in _designs(families, _outlook(size), limit, out["refused"]):
        if g is None:
            break
        if chosen and score > chosen[0] * SLACK:
            if tries == RUNNER_UP_TRIES and not known:
                out["settled"] = False
                break
            tries += 1
        r = _check(g, i, score)
        if isinstance(r, str):
            out["refused"].append((score, used, r))
            continue
        out["best"], best = _tied([*out["best"], r]), min(best, order_of(r))
        if not chosen:
            _lower(best)
    return {**out, "least": min(score, limit()[0])}        # those that came after the limit were left out on the way


# ------------------------------------------------------------------ the search
def _in_turn(pool, workers: int, sizes: list, limit, args=lambda size: ()):
    """(bound, size, its _best_of(size, *args(size))) for the sizes [(bound, size)], which are in the order of their bounds, until one comes after the limit."""
    running, todo = {}, iter(sizes)
    nxt = next(todo, NONE)
    while True:
        while nxt[0] < NEVER and nxt[0] <= limit[0] and len(running) < workers:
            running[pool.submit(_best_of, nxt[1], *args(nxt[1]))] = nxt
            nxt = next(todo, NONE)
        if not running:
            return
        for f in wait(running, return_when=FIRST_COMPLETED).done:
            yield *running.pop(f), f.result()


def _count(refused: list, best: tuple) -> dict:
    """{reason: how many of the refusals [(score, used, reason)] don't come after a design whose order_of() is `best`}."""
    why = {}
    for s, used, r in refused:
        if (round(s, 9), used - 1e-9) <= best:
            why[r] = why.get(r, 0) + 1
    return dict(sorted(why.items()))


def search(target, workload: dict, board, budget: dict, space: dict = None, objective: str = OBJECTIVE, workers: int = None,
           log=lambda *a: None) -> dict:
    """{"ranking": the best design, and behind it any that is as good and uses as much (rank()), "counts",
    "excluded": {status: {why: count}}, "arrays": the best design of each of the best array sizes, best first}. Empty ranking: nothing can be
    chosen. `workers` changes the time it takes, never the result."""
    space = space or target_params(target, workload)
    if not all(hasattr(target, n) for n in ("families", "least_of_size", "least", "grid")):
        out = explore(target, workload, board, budget, space, objective)
        return {**out, "ranking": out["ranking"] and _tied(out["ranking"]), "arrays": []}
    workers = workers or default_workers()
    ctx = multiprocessing.get_context("fork")
    limit = ctx.Array("d", NONE)
    shared = dict(target=target, workload=workload, board=board, budget=budget, objective=objective, space=space)
    sizes = (target.arrays(space, workload) if hasattr(target, "arrays") else
             [dict(zip(target.ARRAY, v)) for v in itertools.product(*(space[n] for n in target.ARRAY))])
    def name(size): return tuple(size.values())
    known, scouts = {}, []             # of array sizes the order_of() of a design that can be built; the tasks that look for one

    def note(size, order, report=False):
        """Keeps a design of an array size, and for the report lowers the limit to the best ones of the best sizes: what comes after them is of no interest."""
        known[name(size)] = min(order, known.get(name(size), NONE))
        if report:
            best = sorted(list(known.values()))[RUNNER_UPS:]
            limit[:] = best[0][0] if best else NEVER, NEVER

    def scout(sizes, report):
        for _, size in sizes:
            scouts.append(pool.submit(_scout, size, not report))
            scouts[-1].add_done_callback(lambda f, size=size: f.exception() or f.result() == NONE or note(size, f.result(), report))
    with mapper_settings(), ProcessPoolExecutor(workers, ctx, _start, (shared, limit)) as pool:
        bounds = pool.map(_outlook, sizes, chunksize=-(-len(sizes) // (16 * workers)) or 1)
        todo = sorted(zip(bounds, sizes), key=lambda x: x[0])              # stable: what is equal keeps the space's order
        # ---- 1. the best design
        scout(todo[::-(-len(todo) // SCOUTS[0]) or 1], False)
        first = list(_in_turn(pool, workers, todo, limit))
        wait(scouts)
        found, refused = ([x for *_, r in first for x in r[k]] for k in ("best", "refused"))
        ranking = _tied(found) if found else []
        chosen = order_of(ranking[0]) if ranking else NONE
        near = [r["structures"] for bound, _, r in first if bound <= chosen[0]]         # which others were searched depends on the workers
        counts = {"array sizes": len(sizes), "array sizes searched": len(near), "structures searched": sum(near)}
        log(f"  {len(sizes):,} array sizes. By their bounds the best design is in one of {len(near):,}, which have {sum(near):,} structures")
        # ---- 2. the best design of each of the best sizes, for the report
        arrays, unsure = [(r, size) for _, size, r in first if r["best"] and order_of(r["best"][0]) == chosen], []
        if ranking:
            limit[:] = NONE
            for _, size, r in first:
                if r["best"]:
                    note(size, order_of(r["best"][0]), True)
            shown = {name(size): r["least"] for _, size, r in first}
            todo = sorted(((shown.get(name(size), bound), size) for bound, size in todo if all(size != x for _, x in arrays)), key=lambda x: x[0])
            scout([x for x in todo[:SCOUTS[1]] if name(x[1]) not in known and x[0] < NEVER], True)
            for _, size, r in _in_turn(pool, workers, todo, limit, lambda size: (chosen, name(size) in known)):
                if r["best"]:
                    arrays.append((r, size))
                    note(size, order_of(r["best"][0]), True)
                elif not r["settled"]:
                    unsure.append((r, size))
        for f in scouts:
            f.result()                 # an error of a target is never lost
    arrays = sorted(arrays, key=lambda a: (*order_of(a[0]["best"][0]), a[0]["best"][0]["key"]))[:1 + RUNNER_UPS]
    last = arrays[-1][0]["best"][0]["score"] if len(arrays) > RUNNER_UPS else NEVER             # a size that may have a design before it is shown without one
    return {"ranking": ranking, "counts": counts, "excluded": {"refused": _count(refused, chosen)},
            "arrays": [{"array": size, "best": r["best"][0], "settled": r["settled"], "refused": _count(r["refused"], order_of(r["best"][0]))} for r, size in arrays]
            + [{"array": size, "best": None, "settled": False, "refused": _count(r["refused"], NONE)} for r, size in unsure if r["least"] <= last]}
