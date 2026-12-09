"""Redraw every figure of the paper from the saved results:

    python -m plotting --out DIR [--results DIR]

Reads only the results (default: results/ of this repository) and writes one PDF per figure into --out.
Needs matplotlib, which is not part of the core install: pip install matplotlib.
"""
import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("linear", "matched_channels", "split_sample_cohorts", "nonlinear_mean", "state_nonlinear",
           "inventory_control")


def draw_all(results_dir, figs_dir):
    """Draw every figure from results_dir into figs_dir; return the sorted names of the files written."""
    figs_dir = Path(figs_dir)
    figs_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for module in MODULES:
        names += [Path(p).name for p in importlib.import_module(f"{__package__}.{module}").draw(results_dir, figs_dir)]
    return sorted(names)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m plotting", description="Redraw every figure of the paper.")
    parser.add_argument("--out", required=True, type=Path, help="directory to write the figure PDFs into")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="saved results (default: results/)")
    args = parser.parse_args(argv)
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        print("python -m plotting needs matplotlib: pip install matplotlib", file=sys.stderr)
        return 1
    for name in draw_all(args.results, args.out):
        print(args.out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
