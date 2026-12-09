"""popqa, the merge step: the options of every question text from a judge run (popqa/src/popqa/merge/).

    python popqa/scripts/judge/run.py --exp merge_starts_all.yaml
"""

from __future__ import annotations

import argparse

from popqa.merge.pipeline import run_merge
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_merge(args.exp)


if __name__ == "__main__":
    main()
