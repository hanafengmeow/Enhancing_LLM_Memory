"""BiPO tune step, the answers run (bipo/src/bipo/tune/): the open question on the tune papers under every setting.

    python bipo/scripts/tune/run.py --exp tune_rewritten_L24.yaml [--shard K/N | --merge-shards N] [--limit N] [--tag T]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

from bipo.tune.pipeline import merge_tune, run_tune

EXPERIMENT = "bipo"


def main(argv=None, model=None, tokenizer=None) -> None:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in bipo/config/experiments/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--shard", metavar="K/N", help="run shard K of N (papers K, K+N, ...) into <run>.shardKofN")
    group.add_argument("--merge-shards", metavar="N", type=int, help="merge the N complete shards into the run (CPU)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    if a.merge_shards is not None:
        merge_tune(a.exp, a.merge_shards, limit=a.limit, tag=a.tag)
    else:
        run_tune(a.exp, shard=parse_shard(a.shard) if a.shard else None, limit=a.limit, tag=a.tag,
                 accept_code_change=a.accept_code_change, model=model, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
