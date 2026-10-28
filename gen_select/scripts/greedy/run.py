"""gen-select Step 1, greedy: one greedy answer to the open question per paper (gen_select/src/gen_select/greedy/).

    python gen_select/scripts/greedy/run.py --exp greedy_full.yaml
"""

from __future__ import annotations

import argparse

from gen_select.greedy.pipeline import run_greedy, merge_greedy
from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in gen_select/config/experiments/)")
    ap.add_argument("--limit", type=int, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--shard", metavar="K/N", help="run shard K of N (papers K, K+N, ...) into <run>.shardKofN")
    group.add_argument("--merge-shards", metavar="N", type=int, help="merge the N complete shards into the run (CPU)")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    if args.merge_shards is not None:
        merge_greedy(args.exp, args.merge_shards, limit=args.limit, tag=args.tag)
    else:
        run_greedy(args.exp, limit=args.limit, tag=args.tag, accept_code_change=args.accept_code_change,
                   shard=parse_shard(args.shard) if args.shard else None)


if __name__ == "__main__":
    main()
