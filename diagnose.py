"""FactorFlow for tests and diagnostics: the same search as main_cli.py with something imposed on it.

    python FactorFlow/diagnose.py config.json --out DIR [options]

    --pin name=value[,value...]   the only values a parameter of the target may take (repeatable). Pinning every
                                  parameter gives one point
    --budget name=amount[,...]    resources that replace the board's budget, e.g. lut=671350,bram=1382
    --utilisation FRACTION        the fraction of the device that replaces the board's
    --evidence LEVEL              only points at least this well supported: measured, cosim, model, unproven (the
                                  default); "failed" refuses nothing, to look at a design that failed
    --objective NAME              "time x share" (FactorFlow's, the default) or "time"
    --target NAME|FILE            one hardware family of targets/, or a target file, instead of all of them
    --workers N                   processes; it never changes the result

What it writes is what main_cli.py writes (choose.py), marked as a diagnostic: `provenance.kind` in ff_arch.json is
"diagnostic" with everything that was imposed, and SUMMARY.txt says so in its first line. It refuses a folder that
holds a choice of FactorFlow's. The result is never FactorFlow's choice, even when nothing was imposed.
"""
import argparse
import json
import os
import sys

from choose import choose, read_config
from design_space import EVIDENCE, OBJECTIVE, OBJECTIVES, TargetError


def parse_value(text: str, like: list):
    """A command-line value, typed like the target's own values for that parameter."""
    kinds = {type(v) for v in like}
    t = text.strip()
    if kinds == {bool}:
        if t.lower() in ("1", "true", "yes", "on"):
            return True
        if t.lower() in ("0", "false", "no", "off"):
            return False
        raise TargetError(f"{text!r} is not a boolean")
    if kinds and kinds <= {int, float, bool}:
        try:
            v = float(t)
        except ValueError:
            raise TargetError(f"{text!r} is not a number")
        return int(v) if v.is_integer() else v
    return t


def pinner(pins: dict):
    """The function that replaces the value lists of the pinned parameters. New values are allowed: the target's legal()
    and evidence judge them like any other."""
    def pin(space: dict) -> dict:
        unknown = sorted(set(pins) - set(space))
        if unknown:
            raise TargetError(f"--pin {unknown[0]}: the target has no such parameter; it has {', '.join(space)}")
        return {n: [parse_value(t, v) for t in pins[n]] if n in pins else v for n, v in space.items()}
    return pin


def assignments(items: list, flag: str) -> dict:
    out = {}
    for item in items:
        name, eq, value = item.partition("=")
        if not (name.strip() and eq and value.strip()):
            raise TargetError(f"{flag} {item!r}: give name=value")
        out[name.strip()] = value
    return out


def keep_choices(out: str) -> None:
    """Refuse to write over a choice of FactorFlow's."""
    path = os.path.join(out, "ff_arch.json")
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f).get("provenance", {}).get("kind") == "choice":
                raise TargetError(f"{out} holds FactorFlow's own choice: write the diagnostic somewhere else")


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="diagnose.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pin", action="append", default=[], metavar="NAME=VALUE[,VALUE]")
    ap.add_argument("--budget", default="", metavar="NAME=AMOUNT[,...]")
    ap.add_argument("--utilisation", type=float)
    ap.add_argument("--evidence", choices=EVIDENCE, default="unproven")
    ap.add_argument("--objective", choices=list(OBJECTIVES), default=OBJECTIVE)
    ap.add_argument("--target")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args(argv)
    try:
        pins = {n: [v for v in t.split(",") if v.strip()] for n, t in assignments(a.pin, "--pin").items()}
        try:
            budget = {n: int(float(v)) for n, v in assignments([x for x in a.budget.split(",") if x.strip()], "--budget").items()}
        except ValueError:
            raise TargetError(f"--budget {a.budget!r}: give amounts, e.g. lut=671350")
        if a.utilisation is not None and not 0 < a.utilisation <= 1:
            raise TargetError("--utilisation takes a fraction of the device in (0, 1]")
        if a.workers is not None and a.workers < 1:
            raise TargetError("--workers takes a positive number")
        cfg = read_config(a.config)
        keep_choices(a.out)
        imposed = {k: v for k, v in (("pinned", pins), ("budget", budget), ("utilisation", a.utilisation),
                                     ("evidence", a.evidence if a.evidence != "unproven" else None),
                                     ("objective", a.objective if a.objective != OBJECTIVE else None),
                                     ("target", a.target and os.path.basename(a.target))) if v}
        best = choose(cfg, a.out, target=a.target, objective=a.objective, evidence_min=a.evidence, budget=budget,
                      utilisation=a.utilisation, pin=pinner(pins), provenance={"kind": "diagnostic", "imposed": imposed},
                      workers=a.workers)
    except TargetError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"Diagnostic, not FactorFlow's choice: {best['key']}: {best['time_ms']:.4f} ms, {best['share']:.1%} of the board "
          f"({best['binding_resource']})\nWritten: {os.path.abspath(a.out)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
