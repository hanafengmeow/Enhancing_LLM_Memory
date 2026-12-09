"""popqa, the sample step: n_samples sampled answers per distinct question text at one temperature (popqa/src/popqa/sample/).

    python popqa/scripts/greedy/run.py --exp sample_t07_n100.yaml --limit 200      (the smoke run: 200 texts spread over all)
    python popqa/scripts/greedy/run.py --exp sample_t07_n100.yaml --shard K/N       (shard K of N; or no --shard: one run)
"""

from __future__ import annotations

import argparse

from popqa.sample.pipeline import run_sample
from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    ap.add_argument("--limit", type=int, help="only N texts spread evenly over all (tag <tag>-smokeN)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    ap.add_argument("--shard", metavar="K/N", help="run shard K of N (texts K, K+N, ...) into <run>.shardKofN")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_sample(args.exp, limit=args.limit, tag=args.tag, accept_code_change=args.accept_code_change,
               shard=parse_shard(args.shard) if args.shard else None)


if __name__ == "__main__":
    main()
