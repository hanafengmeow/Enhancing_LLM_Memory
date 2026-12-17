"""popqa, the answer step: per distinct question text the 32 forced-start candidates (popqa/src/popqa/answer/).

    python popqa/scripts/answer/run.py --exp answer_starts_all.yaml --limit 200      (the smoke run: 200 texts spread over all)
    python popqa/scripts/answer/run.py --exp answer_starts_all.yaml --shard K/N       (shard K of N; or no --shard: one run)
    python popqa/scripts/answer/run.py --exp answer_starts_all.yaml --model llama-3.1-8b --scope popqa --shard K/N   (another model, PopQA's texts)
"""

from __future__ import annotations

import argparse

from popqa.answer.pipeline import run_answer
from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    ap.add_argument("--limit", type=int, help="only N texts spread evenly over all (tag <tag>-smokeN)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    ap.add_argument("--model", help="a key of core/config/models.yaml in place of the experiment file's model "
                                    "(recorded in run.json as model_override); every other setting the file's")
    ap.add_argument("--shard", metavar="K/N", help="run shard K of N (texts K, K+N, ...) into <run>.shardKofN")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    ap.add_argument("--scope", choices=("all", "popqa"), help="the texts asked: popqa = PopQA's own file only (13,068 "
                    "texts), all = the four files (18,647); required with --model; without both, the four files as before "
                    "(recorded in run.json settings.scope when given)")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_answer(args.exp, limit=args.limit, tag=args.tag, accept_code_change=args.accept_code_change,
               shard=parse_shard(args.shard) if args.shard else None, model_key=args.model,
               scope=args.scope)


if __name__ == "__main__":
    main()
