"""popqa, the judge step: every candidate (or direct answer) of a GPU run labelled by the rules, or a rules or subagent
run with the subagents' review imported (popqa/src/popqa/judge/).

    python popqa/scripts/judge/run.py --exp judge_answer_all_rules2.yaml
    python popqa/scripts/judge/run.py --exp judge_answer_all_subagent.yaml     # after export.py and the subagents
"""

from __future__ import annotations

import argparse

from popqa.judge.pipeline import run_judge
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_judge(args.exp)


if __name__ == "__main__":
    main()
