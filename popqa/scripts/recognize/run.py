"""popqa, the recognize step: scheme A or B over each PopQA text's pool (popqa/src/popqa/recognize/).

    python popqa/scripts/recognize/run.py --exp recognize_binary_v1.yaml --model qwen3-32b --k 8 [--limit N] [--shard K/N]
"""

from __future__ import annotations

import argparse

from popqa.recognize.pipeline import run_recognize
from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    ap.add_argument("--model", required=True, help="a key of core/config/models.yaml and of the file's pools table")
    ap.add_argument("--k", required=True, type=int, help="the pool's number of forced starts (8, 16 or 32)")
    ap.add_argument("--limit", type=int, help="a smoke run: this many texts, taken in turn from every relation")
    ap.add_argument("--shard", metavar="K/N", help="run shard K of N (texts K, K+N, ...) into <run>.shardKofN")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_recognize(args.exp, args.model, args.k, limit=args.limit, accept_code_change=args.accept_code_change,
                  shard=parse_shard(args.shard) if args.shard else None)


if __name__ == "__main__":
    main()
