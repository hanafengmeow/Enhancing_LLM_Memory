"""popqa, the judge step: every candidate (or direct answer) of a GPU run labelled by the rules, or a rules or subagent
run with the subagents' review imported (popqa/src/popqa/judge/).

    python popqa/scripts/judge/run.py --exp judge_answer_all_rules2.yaml
    python popqa/scripts/judge/run.py --exp judge_answer_all_subagent.yaml     # after export.py and the subagents
    python popqa/scripts/judge/run.py --exp judge_answer_all_rules2.yaml --model llama-3.1-8b --source-shards 8
"""

from __future__ import annotations

import argparse

from popqa.judge.pipeline import run_judge
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    ap.add_argument("--model", help="a key of core/config/models.yaml in place of the experiment file's model "
                                    "(recorded in run.json as model_override); every other setting the file's")
    ap.add_argument("--source-shards", type=int, help="with --model: the shard count of that model's source run "
                                                     "(never the file's, which is the main model's)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_judge(args.exp, model_key=args.model, source_shards=args.source_shards)


if __name__ == "__main__":
    main()
