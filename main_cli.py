"""FactorFlow: a layer, a precision and a board in, the whole accelerator out.

    python FactorFlow/main_cli.py designs/L128/config.json

config.json is all there is to say:

    {"workload":  {"M": 128, "C": 128, "P": 28, "Q": 28, "R": 3, "S": 3},
     "precision": "fp32",
     "board":     "alveo-u55c"}

The accelerator goes to 1_factorflow/ beside it: ff_arch.json (what the next step reads), check/ff_arch.json,
SUMMARY.txt and search.json (choose.py). FactorFlow decides everything else, so there are no options. Pinning a
parameter is for tests and diagnostics: diagnose.py. Mapping a computation on an architecture you describe
yourself, FactorFlow's original use: mapper_cli.py.
"""
import os
import sys

assert sys.version_info >= (3, 9), "FactorFlow needs Python 3.9 or later"

OUT = "1_factorflow"


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        extra = [a for a in argv if a.startswith("-")] or argv[1:]
        if argv:
            print(f"ERROR: this command takes the path of a config.json and nothing else (got {' '.join(extra)}).\n")
        print(__doc__)
        return 1
    from choose import choose, read_config
    from design_space import TargetError
    out = os.path.join(os.path.dirname(os.path.abspath(argv[0])), OUT)
    try:
        best = choose(read_config(argv[0]), out)
    except TargetError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"Chosen: {best['key']}: {best['time_ms']:.4f} ms, {best['share']:.1%} of the board "
          f"({best['binding_resource']})\nWritten: {out}/ (read SUMMARY.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
