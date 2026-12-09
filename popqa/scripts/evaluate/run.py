"""popqa, the evaluate step: every question scored, the direct answer against the method (popqa/src/popqa/evaluate/).

    python popqa/scripts/evaluate/run.py --exp evaluate_starts_all.yaml
"""

from __future__ import annotations

import argparse

from popqa.evaluate.pipeline import run_evaluate
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_evaluate(args.exp)


if __name__ == "__main__":
    main()
