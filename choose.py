"""
FACTORFLOW'S OUTPUT: runs the search (search.py) for a layer, a precision and a board, and writes the chosen
accelerator, in one folder:

    ff_arch.json         the full specification of the accelerator: all the next step reads
    check/ff_arch.json   the same accelerator on a small layer, for the simulation that checks the generated hardware
    SUMMARY.txt          the choice in words: the design, its time and resources, why it won, the best of the other array sizes
    search.json          the search: the space, how many points were excluded and why, the best of each array size

`provenance` in both ff_arch.json says who made the file: kind "choice" is FactorFlow's own choice (main_cli.py),
kind "diagnostic" a pinned or filtered search (diagnose.py), with what was imposed on it. Every file is a function of
the request alone: no date, path or number of processes in them.
"""
from __future__ import annotations

import collections
import itertools
import json
import os

from design_space import (CONV_DIMS, CONV_EXTRA, OBJECTIVE, OBJECTIVES,
                          TargetError, budget_from_board, capacity_of,
                          load_target, parse_layer, rank, target_names, target_params)
from search import search

FILES = ("ff_arch.json", os.path.join("check", "ff_arch.json"), "SUMMARY.txt", "search.json")
CONFIG_KEYS = ("workload", "precision", "board")
NAMES = {"lut": "LUT", "ff": "registers", "bram": "BRAM", "dsp": "DSP", "bundles": "channels", "uram": "URAM", "milliamps": "core mA"}


# ------------------------------------------------------------------ the request
def read_config(path: str) -> dict:
    """config.json: exactly {"workload": {M, C, P, Q, R, S}, "precision", "board"}, checked."""
    try:
        with open(path) as f:
            cfg = json.load(f)
    except OSError as e:
        raise TargetError(f"{path}: {e.strerror}")
    except ValueError as e:
        raise TargetError(f"{path} is not JSON: {e}")
    if not isinstance(cfg, dict):
        raise TargetError(f"{path}: give an object with {', '.join(CONFIG_KEYS)}")
    unknown, absent = sorted(set(cfg) - set(CONFIG_KEYS)), [k for k in CONFIG_KEYS if k not in cfg]
    if unknown:
        raise TargetError(f"{path}: unknown {', '.join(unknown)}. A config holds {', '.join(CONFIG_KEYS)} and nothing "
                          f"else: every other decision is FactorFlow's (pinning a parameter: diagnose.py)")
    if absent:
        raise TargetError(f"{path}: missing {', '.join(absent)}")
    if isinstance(cfg["workload"], dict) and set(cfg["workload"]) - set(CONV_DIMS):
        raise TargetError(f"{path}: workload: unknown {', '.join(sorted(set(cfg['workload']) - set(CONV_DIMS)))} "
                          f"(a layer is {', '.join(CONV_DIMS)})")
    return check_request(cfg)


def check_request(cfg: dict) -> dict:
    wl = parse_layer(cfg["workload"])
    for k in ("precision", "board"):
        if not isinstance(cfg[k], str):
            raise TargetError(f"{k} must be a name, got {cfg[k]!r}")
    return {"workload": wl, "precision": cfg["precision"], "board": cfg["board"]}


def layer_text(wl: dict) -> str:
    return " ".join(f"{k}={wl[k]}" for k in CONV_DIMS) + "".join(f" {k}={wl[k]}" for k in CONV_EXTRA if wl.get(k, 1) != 1)


# ------------------------------------------------------------------ the choice
def why_nothing(target, wl: dict, board, budget: dict, result: dict, space: dict) -> str:
    """Why the search found no design, in one sentence."""
    if result["counts"].get("structures searched") or result["counts"].get("points"):
        ex = {k: v for k, v in result["excluded"].items() if v}
        return f"no design of the {target.NAME} family can be built within the budget {budget}: {json.dumps(ex)}"
    sample = itertools.islice(itertools.product(*space.values()), 5_000)
    why = collections.Counter(w for w in (target.legal(dict(zip(space, v)), wl) for v in sample) if w)
    return f"the {target.NAME} family cannot build this layer: {why.most_common(1)[0][0] if why else 'empty space'}"


def choose(cfg: dict, out: str, *, target: str = None, objective: str = OBJECTIVE, budget: dict = None,
           utilisation: float = None, pin=None, provenance: dict = None, workers: int = None,
           say=print) -> dict:
    """Search, write the four files into `out`, return the chosen entry. Everything after `out` belongs to diagnose.py:
    main_cli.py passes none of it."""
    wl, names = cfg["workload"], [target] if target else target_names()
    for f in FILES:                                   # a failed run must not leave an older choice behind
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    results, refusals = [], []
    for name in names:                                # every hardware family FactorFlow knows
        t = load_target(name)
        space = target_params(t, wl)
        if cfg["precision"] not in space.get("precision", [cfg["precision"]]):
            refusals.append(f"precision {cfg['precision']!r}: the {t.NAME} family builds {space['precision']}")
            continue
        if "precision" in space:
            space["precision"] = [cfg["precision"]]
        space = pin(space) if pin else space
        try:
            board = t.board(cfg["board"])
        except KeyError as e:
            raise TargetError(str(e).strip('"'))
        limits = budget_from_board(board, budget, utilisation)
        say(f"Searching the {t.NAME} family for {layer_text(wl)}, {cfg['precision']}, on {cfg['board']}")
        r = search(t, wl, board, limits, space, objective, workers, say)
        if not r["ranking"]:
            refusals.append(why_nothing(t, wl, board, limits, r, space))
            continue
        for e in r["ranking"]:
            e["family"] = t.NAME
        results.append(dict(r, target=t, board=board, budget=limits, space=space))
    if not results:
        raise TargetError("; ".join(refusals))
    best = rank([e for r in results for e in r["ranking"]])[0]
    won = next(r for r in results if r["target"].NAME == best["family"])
    t, board, p = won["target"], won["board"], best["params"]

    prov = {"tool": "FactorFlow", "kind": "choice", **(provenance or {}),
            "request": {"workload": {k: v for k, v in wl.items() if k in CONV_DIMS or v != 1},
                        "precision": cfg["precision"], "board": cfg["board"]},
            "objective": objective, "budget": won["budget"],
            "searched": won["counts"]}
    os.makedirs(out, exist_ok=True)
    rule = small = None
    least = t.no_mapping_beats(wl, board) if prov["kind"] == "choice" and hasattr(t, "no_mapping_beats") else None
    if hasattr(t, "spec"):
        write_json(os.path.join(out, "ff_arch.json"), {**t.spec(p, wl, board, best["record"]), "provenance": prov})
        if hasattr(t, "check_layer"):
            small, rule = t.check_layer(p, wl)
            os.makedirs(os.path.join(out, "check"), exist_ok=True)
            write_json(os.path.join(out, "check", "ff_arch.json"),
                       {**t.spec(p, small, board, chosen_for=wl), "provenance": {**prov, "check": {"of": layer_text(wl), "rule": rule}}})
    write_json(os.path.join(out, "search.json"),
               {**prov, "space": won["space"], "counts": won["counts"], "excluded": won["excluded"],
                "chosen": {**row(best), **energy(best, board)}, **({"no_mapping_beats": least} if least else {}),
                "best_of_each_array": [{"array": a["array"], "best": a["best"] and row(a["best"]), "settled": a["settled"],
                                        "refused": a["refused"]}
                                       for a in won["arrays"]]})
    with open(os.path.join(out, "SUMMARY.txt"), "w") as f:
        f.write(summary(cfg, prov, won, best, small, rule, least))
    return best


def row(e: dict) -> dict:
    """An entry as search.json lists it."""
    return {"key": e["key"], "time_ms": round(e["time_ms"], 6), "cycles": round(e["cycles"], 1),
            "clock_mhz": e["clock_mhz"], "share": round(e["share"], 6), "binding_resource": e["binding_resource"],
            "time_x_share": round(e["time_ms"] * e["share"], 6), "resources": e["resources"],
            "params": e["params"]}


def energy(e: dict, board) -> dict:
    """{watts, energy_mj} of the whole card during a run, if the board's power was measured. It is reported, and nothing is chosen by it."""
    return {"watts": round(board.watts(e["resources"]), 1), "energy_mj": round(board.watts(e["resources"]) * e["time_ms"], 3)} if getattr(board, "watts", None) else {}


def write_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


# ------------------------------------------------------------------ SUMMARY.txt
def table(head: list, rows: list) -> list:
    rows = [[str(x) for x in r] for r in [head] + rows]
    w = [max(len(r[i]) for r in rows) for i in range(len(head))]
    return ["  " + "  ".join(x.ljust(w[i]) if i == 0 else x.rjust(w[i]) for i, x in enumerate(r)).rstrip() for r in rows]


def design_row(name: str, e: dict) -> list:
    r = e["resources"]
    return [name, f"{e['time_ms']:.4f}", f"{e['share']:.1%}", f"{OBJECTIVES[OBJECTIVE](e['time_ms'], e['share']):.4f}", f"{e['clock_mhz']:g}",
            *(f"{r[k]:,}" if k in r else "-" for k in ("lut", "ff", "bram", "dsp", "bundles", "milliamps"))]


HEAD = ["", "time [ms]", "share", "time / free", "MHz", "LUT", "registers", "BRAM", "DSP", "channels", "core mA"]


def summary(cfg: dict, prov: dict, won: dict, best: dict, small, rule, least: dict = None) -> str:
    """The choice in words (SUMMARY.txt)."""
    t, board = won["target"], won["board"]
    wl, p, need = cfg["workload"], best["params"], best["resources"]
    device, shell = capacity_of(board), getattr(board, "shell", {})
    out = []
    if prov["kind"] != "choice":
        out += ["DIAGNOSTIC RUN: this is NOT FactorFlow's choice. Imposed: " + json.dumps(prov["imposed"]), ""]
    out += [f"FactorFlow's accelerator for {layer_text(wl)}, {cfg['precision']}, on {cfg['board']}" if prov["kind"] == "choice"
            else f"The design found for {layer_text(wl)}, {cfg['precision']}, on {cfg['board']}",
            f"  {best['key']}", "", "Architecture"]
    if hasattr(t, "describe"):
        d = t.describe(p, wl)
        out += [f"  {k.ljust(max(len(x) for x, _ in d))}  {v}" for k, v in d]
    out += ["", "Predicted time",
            f"  {best['time_ms']:.4f} ms = {best['cycles']:,.0f} cycles at {best['clock_mhz']:g} MHz "
            f"({best['latency_cycles']:,.0f} of the mapping + {best['fixed_cycles']:,.0f} outside it)",
            *(f"  {e['energy_mj']:.1f} mJ, the energy of the whole card, which draws {e['watts']:.0f} W during the run (reported only: nothing is chosen by it)"
              for e in [energy(best, board)] if e), "",
            "Predicted resources (whole device, the vendor's shell included; usable: what a design can use of the board)"]
    out += table(["", "design", "shell", "usable", "share"],
                 [[NAMES.get(r, r), *((f"{need[r]:,}", f"{shell.get(r, 0):,}", f"{device[r]:,.0f}") if r in need else ("", "", "")),
                   f"{s:.1%}" + (" <- the share of the board" if r == best["binding_resource"] else "")]
                  for r, s in best["shares"].items()])
    # ---- why it won
    c = won["counts"]
    many = f"the designs of {c['array sizes']:,} array sizes" if "array sizes" in c else f"{c['points']:,} designs"
    out += ["", "Why this design"]
    if prov["objective"] == OBJECTIVE:
        out += ["  The objective is the smallest time / free part of the board, that is the largest speed x free board: the whole time,",
                "  the host's start included, and what the whole design, the shell included, leaves of the board (1 - its share).",
                f"  Of {many}, all that can be generated, this one has the smallest."]
    else:
        out += [f"  The objective is {prov['objective']}: the smallest of {many}, all that can be generated."]
    out += table(HEAD, [design_row("chosen: " + best["key"], best)])
    if least:
        out += [f"  It is {best['score'] / least['score'] - 1:.1%} above {least['score']:.4f} ({least['time_ms']:.4f} ms with {least['share']:.1%} of the board), which no mapping of this layer can beat with these PEs,",
                "  in any order and any tiles, also if what brings them their numbers cost nothing. So the mappings that can't be generated yet could win no more than that."]
    if won["arrays"]:
        out += ["", "The smallest time / free board of the best array sizes"]
        some = [a for a in won["arrays"] if a["best"]]
        out += table(HEAD, [design_row(a["best"]["key"], a["best"]) for a in sorted(some, key=lambda a: a["best"]["score"])])
        for a in won["arrays"]:
            size = " x ".join(f"{v} {k}" for k, v in a["array"].items())
            if a["best"] is None:
                out.append(f"  {size}: " + ("no point can be built" if a["settled"] else "none of the points tried can be built")
                           + f"; {sum(a['refused'].values()):,} refused ({refused(a)})")
            elif not a["settled"]:
                out.append(f"  {size}: the best of the points tried, a better one may exist")
            elif a["refused"]:
                out.append(f"  {size}: {sum(a['refused'].values()):,} points with a smaller value can't be built ({refused(a)})")
    if rule:
        out += ["", f"The simulation's layer (check/ff_arch.json): {layer_text(small)}", "  " + rule]
    return "\n".join(out) + "\n"


def refused(a: dict) -> str:
    return "; ".join(f"{why} x{n:,}" for why, n in sorted(a["refused"].items()))
