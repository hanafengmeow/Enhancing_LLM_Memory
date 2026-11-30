"""Redraw the figures of a finished evaluate run from its own summary.csv, contrasts.csv and found.csv (figures/ is the
one part of a finished run that may be redrawn: data.md).

    python gen_select/scripts/evaluate/figures.py evaluate/<run id>
"""

from __future__ import annotations

import argparse

from gen_select.evaluate.pipeline import redraw_figures
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the evaluate run (evaluate/<run id>)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    redraw_figures(args.run)


if __name__ == "__main__":
    main()
