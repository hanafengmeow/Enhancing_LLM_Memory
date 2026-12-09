"""popqa, the choose step: the choice question over every question text's options (popqa/src/popqa/choose/).

    python popqa/scripts/choose/run.py --exp choose_starts_all.yaml [--shard K/N]
"""

from __future__ import annotations

import argparse

from popqa.choose.pipeline import run_choose
from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    ap.add_argument("--shard", metavar="K/N", help="run shard K of N (texts K, K+N, ...) into <run>.shardKofN")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_choose(args.exp, accept_code_change=args.accept_code_change, shard=parse_shard(args.shard) if args.shard else None)


if __name__ == "__main__":
    main()
