"""popqa, the select step: one answer per PopQA question from a recognize run's scores, or from a merge run's option
frequencies (the same-pool control) (popqa/src/popqa/select/).

    python popqa/scripts/select/run.py --exp select_v1.yaml --scores recognize/<run id> --shards N
    python popqa/scripts/select/run.py --exp select_v1.yaml --frequency merge/<run id>
"""

from __future__ import annotations

import argparse

from popqa.select.pipeline import run_select
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores", help="the recognize run: recognize/<run id>, without a shard suffix (needs --shards)")
    source.add_argument("--frequency", help="the frequency control: a merge run, merge/<run id>")
    ap.add_argument("--shards", type=int, help="the recognize run's number of shards (1: an unsharded run)")
    args = ap.parse_args(argv)
    if (args.scores is None) != (args.shards is None):
        ap.error("--shards goes with --scores, and only with it")
    use_experiment(EXPERIMENT)
    if args.frequency:
        run_select(args.exp, frequency=args.frequency)
    else:
        run_select(args.exp, args.scores, args.shards)


if __name__ == "__main__":
    main()
