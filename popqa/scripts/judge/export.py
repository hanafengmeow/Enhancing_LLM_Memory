"""popqa, the judge step: export a subagent review's batches (popqa/src/popqa/judge/review.py).

    python popqa/scripts/judge/export.py --exp judge_answer_all_subagent.yaml
"""

from __future__ import annotations

import argparse

from popqa.judge.pipeline import run_export
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_export(args.exp)


if __name__ == "__main__":
    main()
