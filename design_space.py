"""
CHOOSING THE ACCELERATOR: what a hardware family tells FactorFlow, and how one design is priced and compared.

A TARGET is a hardware family: a parameter space whose points are accelerators, with what can be built and what
every point costs on a board. FactorFlow enumerates the space, maps the layer onto the points, and chooses one by
its objective. This file knows no hardware: a target's is in targets/<name>/target.py, a board's in boards/.
search.py searches a space, choose.py writes the result (main_cli.py: the choice; diagnose.py: pinned and
filtered searches, for tests and diagnostics).

THE OBJECTIVE is part of FactorFlow, not an option: the smallest

    execution time  /  free part of the board,

which is the largest speed x free board. The time is the whole time the user waits, the host's start included. The free part is
what the design leaves of the board, 1 - its share. The share is the largest, over everything the board can run out of, of what
the whole design takes of it, the vendor's shell included, against what a design can use of it: a chip is full before its last
LUT is taken, and the board says at which part (usable, boards/board.py). What it can run out of is the board's share_resources
(LUT, registers, DSP, BRAM, memory channels, the current of the chip's core supply) and the wires: of the region that needs most of
its own, and of the boundary between two regions that is crossed most. The current is the largest share of a kernel with a fast clock
and few LUTs a PE: it grows with the MACs a second, whatever unit does them. Adding the resources up instead of taking the largest
would let a resource hardly used hide the one that is running out.

Why a product of two gains. Each aim is a gain with a zero of its own: a design that never ends has no speed, and one that takes
all it can use saves no board. The product is zero at both ends, and between them it treats the two alike: 1% more speed is worth
1% more free board. It needs no weight, and no unit or reference design either: they would only multiply it, for every design.

Why it gives every layer one best size. An array n times as large is about n times as fast, W/n, and takes about n times the
board, u n. With T0 the start and A what the shell leaves of the board, (A - u n) / (T0 + W/n) is largest at
n = (W / T0) (sqrt(1 + A T0 / (W u)) - 1). For a layer so long that the start doesn't count this is n = A / (2 u), half of what the
shell leaves, and for a shorter layer it is less. The usual product time x share has no size of its own: without the start and
the shell it is W u for every n, so these two would decide the size alone, and for a long layer the largest array that fits would
be as good as any: nothing would be saved.

THE TARGET MODULE (a Python file; its numbers live there, as data)

    NAME                                  the family's name
    params(workload) -> {name: [values]}  the space: the product of the value lists (its "precision" values are
                                          the ones the family can build)
    legal(p, workload) -> None | str      why the generator cannot build point p for this workload; None if it can
    build(p, workload, board) -> Arch     point p as a FactorFlow architecture, carrying these attributes:
        .resources     {resource: amount}, e.g. lut, ff, dsp, bram, bundles, shell included
        .clock_mhz     the clock it runs at
        .fixed_cycles  cycles that no level carries (an output tail, the launch and completion of a runtime)
        .wires         optional: {name: share} of the board's wires that are taken, the shell's included
        .refused       optional: None, or why the design cannot exist on the board, which only building it tells
    board(name) -> board                  the board's data (boards/board.py)
  optional
    key(p) -> str                         a short unique name for point p
    resources(p, workload, board)         what build() attaches, without building: FactorFlow filters on them first
    points(space, workload) -> iterator   the legal points, each once, instead of the whole product
    mapped_layer(p, workload) -> workload the layer FactorFlow maps for point p when the hardware runs a padded one
    spec(p, workload, board, record, chosen_for) -> dict   the full specification of the point, written as ff_arch.json;
                                          record: FactorFlow's mapping. chosen_for: the layer the design was chosen for,
                                          when workload is the one the simulation runs
    describe(p, workload) -> [(name, value)]        the point in words, for SUMMARY.txt
    check_layer(p, workload) -> (workload, str)     the small layer the simulation runs, and the rule that chose it
    no_mapping_beats(workload, board) -> {score, time_ms, share, ...}       the smallest value of the objective that any mapping of the
                                          layer could have with the family's PEs, whether legal() refuses it or not: the summary
                                          says how far above it the choice is
  for a large space (search.py needs them all, or searches point by point)
    ARRAY                                 the parameters that give the array's size: the search is split by them, and the
                                          summary shows the best design of each of the best sizes
    families(space, workload) -> iterator           the legal STRUCTURES, that is the combinations of the parameters that decide the array and how it computes the layer,
                                          in families: (some of the parameters, [the legal values of the others, {name: value}])
    least_of_size(size, space, workload, board) -> [(ms, resources)]        what no design of an array size {name: value} beats: it is
                                          as slow as one of the pairs or slower, and takes no less
    least(family, space, workload, board) -> iterator       the same for a family, closer and closer and with more and more work: lists of
                                          [(ms, resources)], one for all its structures or one for each
    grid(q, space, workload, board) -> Grid every point of structure q at once: .points (their number), .shape, .time_ms
                                          and .resources (arrays that broadcast to .shape), .point(i) (the point at flat
                                          index i). The resources must be build()'s, and the time never more than its:
                                          the search checks both on every point it builds. Optional: .wires, a share of the
                                          wires that none of its floorplans goes below, and .wires_at(i), a closer one of one
                                          point, infinite if it fits nowhere
    arrays(space, workload) -> [{name: value}]      optional: the sizes to search, instead of every combination of their values

BUDGET: what a design can use of the board's device, plus its fixed_limits (e.g. AXI bundles).

TIME of a point: (latency + fixed_cycles) / clock_mhz, FactorFlow's latency for the point's architecture plus its
fixed cycles, at its clock.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import io
import itertools
import os
import pickle
import sys

import numpy as np

from settings import Settings
from computations import Shape, conv_coupling_with_stride_and_batches
from engine import run_engine, resultRecord, timeRecord
from model import Wart

TARGETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets")


def time_per_free_board(time_ms, share):
    """The objective, on numbers and on arrays. Infinite for a design that leaves nothing of what it can use."""
    with np.errstate(divide="ignore"):
        return np.divide(time_ms, np.maximum(1 - share, 0.0))


# {objective: score of (time in ms, share of the board)}. FactorFlow's choice uses OBJECTIVE; the others exist for
# diagnose.py only.
OBJECTIVE = "time / free board"
OBJECTIVES = {OBJECTIVE: time_per_free_board, "time": lambda time_ms, share: time_ms * 1.0}
CONV_DIMS = ("M", "C", "P", "Q", "R", "S")
CONV_EXTRA = {"N": 1, "Pstride": 1, "Qstride": 1, "Rdilation": 1, "Sdilation": 1}
REQUIRED = ("NAME", "params", "legal", "build", "board")
# Attributes a target attaches to an architecture that do not change its mapping.
ANNOTATIONS = ("name", "resources", "clock_mhz", "fixed_cycles", "wires", "refused")


class TargetError(Exception):
    """The target or the request is malformed; the message says how."""


# ------------------------------------------------------------------ the target
def target_names() -> list:
    """The targets FactorFlow has: the packages of targets/ with a target.py."""
    if not os.path.isdir(TARGETS_DIR):
        return []
    return sorted(d for d in os.listdir(TARGETS_DIR)
                  if os.path.isfile(os.path.join(TARGETS_DIR, d, "target.py")))


def load_target(target : str):
    """The target module called `target` (a name in targets/), or the one in the file `target`
    (a path), checked against the interface."""
    if target in target_names():
        module = importlib.import_module(f"targets.{target}.target")
    elif os.path.isfile(target):
        name = "ff_target_" + hashlib.sha1(os.path.abspath(target).encode()).hexdigest()[:10]
        spec = importlib.util.spec_from_file_location(name, target)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    else:
        raise TargetError(f"target {target!r} does not exist: give one of {target_names()} "
                          f"or the path of a target file")
    missing = [attr for attr in REQUIRED if not hasattr(module, attr)]
    if missing:
        raise TargetError(f"target {target!r} does not define {missing} (a target defines "
                          f"{list(REQUIRED)}; see FactorFlow/design_space.py)")
    return module


def parse_layer(dims) -> dict:
    """A convolution's sizes from {dim: size}: M, C, P, Q, R, S and, when the hardware's batch, stride and dilation are
    stated, N, Pstride, Qstride, Rdilation, Sdilation. Returns every dim, the unstated extra ones at 1."""
    if not isinstance(dims, dict):
        raise TargetError(f"workload: give the layer as {{{', '.join(CONV_DIMS)}}}, got {dims!r}")
    unknown = sorted(set(dims) - set(CONV_DIMS) - set(CONV_EXTRA))
    absent = [d for d in CONV_DIMS if d not in dims]
    if unknown or absent:
        raise TargetError("workload: " + "; ".join([f"unknown {', '.join(unknown)}"]*bool(unknown)
                                                   + [f"missing {', '.join(absent)}"]*bool(absent))
                          + f" (a layer is {', '.join(CONV_DIMS)})")
    out = {k: dims.get(k, CONV_EXTRA.get(k)) for k in list(CONV_DIMS) + list(CONV_EXTRA)}
    for k, v in out.items():
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise TargetError(f"workload: {k} must be a positive integer, got {v!r}")
    return out


def target_params(target, workload : dict) -> dict:
    """The target's space for this workload: {name: [values]}."""
    fn = target.params
    takes = len([p for p in inspect.signature(fn).parameters.values()
                 if p.default is inspect.Parameter.empty and p.kind in
                 (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)])
    space = fn(workload) if takes else fn()
    if not isinstance(space, dict) or not all(isinstance(v, (list, tuple)) for v in space.values()):
        raise TargetError("params() must return {name: [values]}")
    return {k: list(v) for k, v in space.items()}


def budget_from_board(board, overrides : dict = None, utilisation = None) -> dict:
    """What a design can use of the board (capacity_of), then the overrides. `utilisation` replaces the usable part of every
    resource of the device if given."""
    budget = {r: int(n) for r, n in capacity_of(board, utilisation).items()}
    for res, v in (overrides or {}).items():
        budget[res] = v
    return budget


def point_key(target, p : dict) -> str:
    if hasattr(target, "key"):
        return target.key(p)
    return "/".join(f"{k}={v}" for k, v in p.items())


# ------------------------------------------------------------------ the objective
def capacity_of(board, part : float = None) -> dict:
    """{resource: how much of it a design can use}: the usable part of the device's (`part` of each if given), and the ones the
    board has a fixed number of (memory channels)."""
    usable = getattr(board, "usable", None) or {}
    return {**{r: round(n * (usable.get(r, 1) if part is None else part), 6) for r, n in (getattr(board, "device", None) or {}).items()},
            **(getattr(board, "fixed_limits", None) or {})}


def shares_of(need : dict, board) -> dict:
    """{resource: need / capacity}, the shell included, over the board's share_resources (every resource of the board the design
    reports if it names none). Works on numbers and on arrays."""
    device = capacity_of(board)
    names = [r for r in getattr(board, "share_resources", None) or device if r in need]
    missing = [r for r in names if not device.get(r)]
    if missing or not names:
        raise TargetError(f"the objective needs the board's capacity of {missing or 'at least one resource'}")
    return {r: need[r] / device[r] for r in names}


def objective_of(need : dict, time_ms : float, board, objective : str = OBJECTIVE, wires : dict = None) -> dict:
    """{score, share, binding_resource, shares} of one design: score is what the search minimises. wires: its shares of the
    board's wires, when they are known."""
    shares = {**shares_of(need, board), **(wires or {})}
    binding = max(shares, key=lambda r: (shares[r], r))
    if shares[binding] <= 0 or time_ms <= 0:
        raise TargetError(f"the objective is undefined: share {shares[binding]}, time {time_ms} ms")
    return {"score": OBJECTIVES[objective](time_ms, shares[binding]), "share": shares[binding],
            "binding_resource": binding, "shares": shares}


def order_of(e : dict) -> tuple:
    """What a design is ranked by, smallest first: its score, then what it uses of all the resources together (their shares added up, the wires' apart),
    rounded, so that float noise can't split a tie."""
    return round(float(e["score"]), 9), round(sum(s for r, s in e["shares"].items() if r in e["resources"]), 9)


def rank(entries : list) -> list:
    """The entries, best first, each given its "rank" (1 = chosen): in the order of order_of(), then of their keys."""
    out = sorted(entries, key=lambda e: (*order_of(e), e["key"]))
    for i, entry in enumerate(out):
        entry["rank"] = i + 1
    return out


# ------------------------------------------------------------------ mapping
def archSignature(arch) -> str | None:
    """A digest of everything in an architecture that its mapping depends on (the
    target's annotations removed): two equal digests are two identical
    architectures, which map identically. None if it cannot be computed."""
    saved = {k: arch.__dict__.pop(k) for k in ANNOTATIONS if k in arch.__dict__}
    try:
        return hashlib.sha256(pickle.dumps(arch, protocol=4)).hexdigest()
    except Exception:
        return None
    finally:
        arch.__dict__.update(saved)


def map_point(arch, comp : Shape, coupling, bias_read : bool, memo : dict) -> tuple[dict, bool]:
    """FactorFlow's mapping of one architecture, as a result record (engine.resultRecord,
    shared and read-only: its "name" is the first architecture mapped with it).
    Returns (record, reused): an identical architecture mapped before is not mapped again."""
    sig = archSignature(arch)
    if sig is not None and sig in memo:
        return memo[sig], True
    arch.checkCouplingCompatibility(coupling, comp)
    arch.fitConstraintsToComp(comp, enforce = True)
    edp, mops, energy, latency, utilization, end_time, arch = run_engine(arch, comp, coupling, bias_read)
    wart = Wart(arch, comp, bias_read)
    rec = resultRecord(arch, wart, edp, energy, latency, utilization, end_time)
    if sig is not None:
        memo[sig] = rec
    return rec, False


@contextlib.contextmanager
def quiet_settings(**wanted):
    """Settings as the target search needs them, restored afterwards; FactorFlow
    announces every change, so the announcements are swallowed."""
    saved = {k: getattr(Settings, k) for k in wanted}
    with contextlib.redirect_stdout(io.StringIO()):
        for k, v in wanted.items():
            setattr(Settings, k, v)
    try:
        yield
    finally:
        with contextlib.redirect_stdout(io.StringIO()):
            for k, v in saved.items():
                setattr(Settings, k, v)


# ------------------------------------------------------------------ one point
def over_budget(need : dict, budget : dict) -> list:
    return sorted(r for r in need if r in budget and need[r] > budget[r])


def evaluate(target, p : dict, workload : dict, board, memos : dict, objective : str = OBJECTIVE) -> dict | str:
    """Point p built, mapped by FactorFlow and priced: {key, params, time_ms, cycles, latency_cycles, fixed_cycles,
    clock_mhz, resources, score, share, ..., record (FactorFlow's mapping)}, or why the board can't hold it. `memos` keeps
    the mappings of identical architectures (they differ only in what changes resources, clock or fixed cycles)."""
    key = point_key(target, p)
    arch = target.build(p, workload, board)
    arch.name = key
    for attr in ("resources", "clock_mhz", "fixed_cycles"):
        if not hasattr(arch, attr):
            raise TargetError(f"{key}: build() returned an architecture without .{attr}")
    if getattr(arch, "refused", None):
        return arch.refused
    need = dict(arch.resources)
    if hasattr(target, "resources") and dict(target.resources(p, workload, board)) != need:
        raise TargetError(f"{key}: the target's resources() disagree with what build() attaches: {need}")
    layer = target.mapped_layer(p, workload) if hasattr(target, "mapped_layer") else workload
    comp, memo = memos.setdefault(tuple(sorted(layer.items())), (Shape(**layer), {}))
    coupling = getattr(target, "COUPLING", conv_coupling_with_stride_and_batches)
    rec, reused = map_point(arch, comp, coupling, False, memo)
    t = timeRecord(arch, rec["latency"])
    return {"key": key, "params": p, "time_ms": t["time_ms"], "cycles": t["cycles"], "latency_cycles": rec["latency"],
            "fixed_cycles": t["fixed_cycles"], "clock_mhz": t["clock_mhz"], "resources": need,
            **objective_of(need, t["time_ms"], board, objective, getattr(arch, "wires", None)), "record": rec, "reused": reused}


def mapper_settings():
    """FactorFlow's mapper as the search needs it: one thread, silent, the fastest mapping of each architecture."""
    return quiet_settings(MULTITHREADED = False, VERBOSE = False, OBJECTIVE = "latency")


def explore(target, workload : dict, board, budget : dict, space : dict = None, objective : str = OBJECTIVE) -> dict:
    """The reference search: every point of the space, one after the other, each legal, within `budget`, then built and
    mapped; {"ranking", "counts", "excluded"}. search.py returns the same choice without visiting every point; a target
    without the functions for a large space is searched here."""
    space = space or target_params(target, workload)
    visit = (target.points(space, workload) if hasattr(target, "points") else
             (dict(zip(space, values)) for values in itertools.product(*space.values())))
    counts = {"points": 0, "illegal": 0, "over budget": 0, "refused": 0, "mapped": 0, "architectures mapped": 0}
    excluded = {}
    ranking, memos = [], {}

    def drop(status, why):
        counts[status] += 1
        excluded.setdefault(status, {})
        excluded[status][why] = excluded[status].get(why, 0) + 1

    with mapper_settings():
        for p in visit:
            counts["points"] += 1
            why = target.legal(p, workload)
            if why:
                drop("illegal", why)
                continue
            need = (target.resources(p, workload, board) if hasattr(target, "resources")
                    else target.build(p, workload, board).resources)
            over = over_budget(need, budget)
            if over:
                drop("over budget", "over budget: " + ", ".join(over))
                continue
            entry = evaluate(target, p, workload, board, memos, objective)
            if isinstance(entry, str):
                drop("refused", entry)
                continue
            counts["mapped"] += 1
            counts["architectures mapped"] += not entry.pop("reused")
            ranking.append(entry)
    return {"ranking": rank(ranking), "counts": counts, "excluded": excluded}
