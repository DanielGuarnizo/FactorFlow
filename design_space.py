"""
CHOOSING THE ACCELERATOR: what a hardware family tells FactorFlow, and how one design is priced and compared.

A TARGET is a hardware family: a parameter space whose points are accelerators, with what can be built and what
every point costs on a board. FactorFlow enumerates the space, maps the layer onto the points, and chooses one by
its objective. This file knows no hardware: a target's is in targets/<name>/target.py, a board's in boards/.
search.py searches a space, choose.py writes the result (main_cli.py: the choice; diagnose.py: pinned and
filtered searches, for tests and diagnostics).

THE OBJECTIVE is part of FactorFlow, not an option: the smallest

    execution time  x  share of the board,

the share being the largest, over the board's share_resources (LUT, registers, DSP, BRAM), of
(design - shell) / device: the vendor shell is there whatever is built. Two designs whose products differ by less
than MODEL_ERROR count as equal, because the model cannot tell them apart, and the faster one is chosen (then fewer
LUT, then the key, so the result is deterministic).

THE TARGET MODULE (a Python file; its numbers live there, as data)

    NAME                                  the family's name
    params(workload) -> {name: [values]}  the space: the product of the value lists (its "precision" values are
                                          the ones the family can build)
    legal(p, workload) -> None | str      why the generator cannot build point p for this workload; None if it can
    build(p, workload, board) -> Arch     point p as a FactorFlow architecture, carrying four attributes:
        .resources     {resource: amount}, e.g. lut, ff, dsp, bram, bundles, shell included
        .clock_mhz     the clock it runs at
        .fixed_cycles  cycles that no level carries (an output tail, the launch and completion of a runtime)
        .evidence      {feature: tag}: what each feature of the point rests on
    board(name) -> board                  the board's data (boards/board.py)
  optional
    key(p) -> str                         a short unique name for point p
    resources(p, workload, board), evidence(p, workload)
                                          what build() attaches, without building: FactorFlow filters on them first
    points(space, workload) -> iterator   the legal points, each once, instead of the whole product
    mapped_layer(p, workload) -> workload the layer FactorFlow maps for point p when the hardware runs a padded one
    evidence_basis(p, workload) -> {feature: str}   what each evidence tag rests on (which run, which toolchain)
    spec(p, workload, board, arch, record) -> dict  the full specification of the point, written as ff_arch.json
    describe(p, workload) -> [(name, value)]        the point in words, for SUMMARY.txt
    check_layer(p, workload) -> (workload, str)     the small layer the simulation runs, and the rule that chose it
  for a large space (search.py needs both, or searches point by point)
    structures(space, workload) -> iterator         the legal combinations of the parameters that decide the array
    grid(q, space, workload, board, failed) -> Grid every point of structure q at once: .points (their number),
                                          .failed {why: number left out as failed, unless `failed`}, .shape, .time_ms, .resources and
                                          .ok (arrays that broadcast to .shape), .point(i) (the point at flat index
                                          i). Its numbers must be build()'s and FactorFlow's latency: the search
                                          compares them on every point it maps and stops if they differ
    ARRAY                                 the parameters of a structure that give the array's size: the search is
                                          split by them, and the summary shows the best design of each size

EVIDENCE tags, strongest first: "measured" (ran on the board), "cosim" (ran in a simulation of the generated
hardware), "model" (priced from measurements of other points), "unproven" (nothing measured supports it), "failed"
(built, and failed: did not route, did not close timing, computed wrong; or beyond what a failure or a measurement of
others supports, by a rule the target states). A point is as strong as its weakest
feature. A point with a failed feature is never chosen; unproven ones may be, and are reported as such.

BUDGET: the board's device x its utilisation_target, plus its fixed_limits (e.g. AXI bundles).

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
import time

from settings import Settings
from computations import Shape, conv_coupling_with_stride_and_batches
from engine import run_engine, resultRecord, timeRecord
from model import Wart

TARGETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets")
# How far the model's time is from the card's: 0.1 % to 4.8 % over the five designs FactorFlow predicted and the card
# ran (engineering log F266 - F275: g8c8n128 0.1 %, g4c8free 0.8 %, g64ff 2.9 %, g8c4free 4.8 %, all at their routed
# clock). Two designs whose objective differs by less are not told apart by the model.
MODEL_ERROR = 0.05
# {objective: (score of (time in ms, share of the board), the relative difference that counts as equal)}. FactorFlow's
# choice uses OBJECTIVE; the others exist for diagnose.py only.
OBJECTIVE = "time x share"
OBJECTIVES = {OBJECTIVE: (lambda time_ms, share: time_ms * share, MODEL_ERROR),
              "time": (lambda time_ms, share: time_ms * 1.0, 0.0)}
EVIDENCE = ("measured", "cosim", "model", "unproven", "failed")
EVIDENCE_RANK = {tag: i for i, tag in enumerate(EVIDENCE)}
CONV_DIMS = ("M", "C", "P", "Q", "R", "S")
CONV_EXTRA = {"N": 1, "Pstride": 1, "Qstride": 1, "Rdilation": 1, "Sdilation": 1}
REQUIRED = ("NAME", "params", "legal", "build", "board")
# Attributes a target attaches to an architecture that do not change its mapping.
ANNOTATIONS = ("name", "resources", "clock_mhz", "fixed_cycles", "evidence")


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
    """The whole device times the board's utilisation target, plus its fixed limits,
    then the overrides. `utilisation` replaces the board's target if given."""
    device = dict(getattr(board, "device", {}) or {})
    target_u = utilisation if utilisation is not None else getattr(board, "utilisation_target", 1.0)
    budget = {}
    for res, cap in device.items():
        u = target_u.get(res, 1.0) if isinstance(target_u, dict) else target_u
        budget[res] = int(cap*u)
    budget.update(dict(getattr(board, "fixed_limits", {}) or {}))
    for res, v in (overrides or {}).items():
        budget[res] = v
    return budget


def weakest(evidence : dict) -> str:
    """The weakest tag of a point's evidence ("measured" for a point with no features)."""
    for tag in evidence.values():
        if tag not in EVIDENCE_RANK:
            raise TargetError(f"evidence tag {tag!r} is not one of {list(EVIDENCE)}")
    return max(evidence.values(), key=EVIDENCE_RANK.get, default="measured")


def point_key(target, p : dict) -> str:
    if hasattr(target, "key"):
        return target.key(p)
    return "/".join(f"{k}={v}" for k, v in p.items())


# ------------------------------------------------------------------ the objective
def shares_of(need : dict, board) -> dict:
    """{resource: (need - shell) / device} over the board's share_resources (every device resource the design reports
    if it names none). Works on numbers and on arrays."""
    device = dict(getattr(board, "device", {}) or {})
    shell = dict(getattr(board, "shell", {}) or {})
    names = [r for r in getattr(board, "share_resources", None) or device if r in need]
    missing = [r for r in names if not device.get(r)]
    if missing or not names:
        raise TargetError(f"the objective needs the board's capacity of {missing or 'at least one resource'}")
    return {r: (need[r] - shell.get(r, 0)) / device[r] for r in names}


def objective_of(need : dict, time_ms : float, board, objective : str = OBJECTIVE) -> dict:
    """{score, share, binding_resource, shares} of one design: score is what the search minimises."""
    shares = shares_of(need, board)
    binding = max(shares, key=lambda r: (shares[r], r))
    if shares[binding] <= 0 or time_ms <= 0:
        raise TargetError(f"the objective is undefined: share {shares[binding]}, time {time_ms} ms")
    return {"score": OBJECTIVES[objective][0](time_ms, shares[binding]), "share": shares[binding],
            "binding_resource": binding, "shares": shares}


def rank_key(entry : dict) -> tuple:
    """Fastest first; on equal time fewer LUT, then the key (rounded to a thousandth of a
    cycle at 1 MHz, so float noise cannot split a tie)."""
    return (round(entry["time_ms"], 9), entry["resources"].get("lut", 0), entry["key"])


def rank(entries : list, objective : str = OBJECTIVE) -> list:
    """The entries, best first, each given its "rank" (1 = chosen) and "equal" (its score is within the objective's
    tie of the best): the equal ones by rank_key(), the fastest first, then the others by score."""
    if not entries:
        return []
    limit = min(e["score"] for e in entries) * (1 + OBJECTIVES[objective][1])
    out = sorted(entries, key=lambda e: (0, *rank_key(e)) if e["score"] <= limit else (1, e["score"], *rank_key(e)))
    for i, entry in enumerate(out):
        entry["rank"], entry["equal"] = i + 1, entry["score"] <= limit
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
def evidence_of(target, p : dict, workload : dict, board) -> dict:
    """The point's evidence, its tags checked."""
    ev = dict(target.evidence(p, workload) if hasattr(target, "evidence") else target.build(p, workload, board).evidence)
    bad = {f: tag for f, tag in ev.items() if tag not in EVIDENCE_RANK}
    if bad:
        raise TargetError(f"{point_key(target, p)}: evidence tags {bad} are not among {list(EVIDENCE)}")
    return ev


def over_budget(need : dict, budget : dict) -> list:
    return sorted(r for r in need if r in budget and need[r] > budget[r])


def refusal(ev : dict, evidence_min : str = "unproven"):
    """None, or why a point with this evidence cannot be chosen: (status, reason). evidence_min "failed" refuses
    nothing (diagnose.py: to look at a design that failed)."""
    if evidence_min == "failed":
        return None
    failed = sorted(f for f, tag in ev.items() if tag == "failed")
    if failed:
        return "failed", "failed: " + ", ".join(failed)
    weak = sorted(f for f, tag in ev.items() if EVIDENCE_RANK[tag] > EVIDENCE_RANK[evidence_min])
    return ("below evidence", f"below {evidence_min}: " + ", ".join(weak)) if weak else None


def evaluate(target, p : dict, workload : dict, board, memos : dict, objective : str = OBJECTIVE, ev : dict = None) -> dict:
    """Point p built, mapped by FactorFlow and priced: {key, params, time_ms, cycles, latency_cycles, fixed_cycles,
    clock_mhz, resources, evidence, weakest_evidence, score, share, ..., record (FactorFlow's mapping)}. `memos` keeps the
    mappings of identical architectures (they differ only in what changes resources, clock, fixed cycles or evidence)."""
    key = point_key(target, p)
    arch = target.build(p, workload, board)
    arch.name = key
    for attr in ("resources", "clock_mhz", "fixed_cycles", "evidence"):
        if not hasattr(arch, attr):
            raise TargetError(f"{key}: build() returned an architecture without .{attr}")
    need = dict(target.resources(p, workload, board)) if hasattr(target, "resources") else dict(arch.resources)
    if dict(arch.resources) != need or (ev is not None and dict(arch.evidence) != ev):
        raise TargetError(f"{key}: the target's resources()/evidence() disagree with what build() attaches: "
                          f"{need} vs {dict(arch.resources)}, {ev} vs {dict(arch.evidence)}")
    layer = target.mapped_layer(p, workload) if hasattr(target, "mapped_layer") else workload
    comp, memo = memos.setdefault(tuple(sorted(layer.items())), (Shape(**layer), {}))
    coupling = getattr(target, "COUPLING", conv_coupling_with_stride_and_batches)
    rec, reused = map_point(arch, comp, coupling, False, memo)
    t = timeRecord(arch, rec["latency"])
    return {"key": key, "params": p, "time_ms": t["time_ms"], "cycles": t["cycles"], "latency_cycles": rec["latency"],
            "fixed_cycles": t["fixed_cycles"], "clock_mhz": t["clock_mhz"], "resources": need,
            "evidence": dict(arch.evidence), "weakest_evidence": weakest(arch.evidence),
            **objective_of(need, t["time_ms"], board, objective), "record": rec, "reused": reused}


def mapper_settings():
    """FactorFlow's mapper as the search needs it: one thread, silent, the fastest mapping of each architecture."""
    return quiet_settings(MULTITHREADED = False, VERBOSE = False, OBJECTIVE = "latency")


def explore(target, workload : dict, board, budget : dict, evidence_min : str = "unproven", space : dict = None,
            objective : str = OBJECTIVE) -> dict:
    """The reference search: every point of the space, one after the other, each legal, not failed, supported at least by
    `evidence_min`, within `budget`, then mapped; {"ranking", "counts", "excluded"}. search.py returns the same choice
    without visiting every point; a target without structures() and grid() is searched here."""
    space = space or target_params(target, workload)
    visit = (target.points(space, workload) if hasattr(target, "points") else
             (dict(zip(space, values)) for values in itertools.product(*space.values())))
    counts = {"points": 0, "illegal": 0, "failed": 0, "below evidence": 0, "over budget": 0, "mapped": 0,
              "architectures mapped": 0}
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
            ev = evidence_of(target, p, workload, board)
            no = refusal(ev, evidence_min)
            if no:
                drop(*no)
                continue
            need = (target.resources(p, workload, board) if hasattr(target, "resources")
                    else target.build(p, workload, board).resources)
            over = over_budget(need, budget)
            if over:
                drop("over budget", "over budget: " + ", ".join(over))
                continue
            entry = evaluate(target, p, workload, board, memos, objective, ev)
            counts["mapped"] += 1
            counts["architectures mapped"] += not entry.pop("reused")
            ranking.append(entry)
    return {"ranking": rank(ranking, objective), "counts": counts, "excluded": excluded}
