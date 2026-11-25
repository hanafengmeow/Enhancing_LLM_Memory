"""starts_choice, the answer step (starts_choice/src/starts_choice/answer/; GPU): the pools, the forward scores and the
choice questions of every paper of the experiment's input file, or of one shard of it.

    python starts_choice/scripts/answer/run.py --exp answer_test_v3.yaml [--shard I/N] [--limit N] [--tag T]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

from starts_choice.answer.pipeline import run_answer

EXPERIMENT = "starts_choice"


def main(argv=None, model=None, tokenizer=None):
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'. Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--shard", metavar="I/N", default=None,
                    help="shard I of N: papers I-1, I-1+N, ... of the input file, into the run <tag>-s<I>of<N>")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN; never on the test part)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_answer(a.exp, shard=parse_shard(a.shard) if a.shard else None, limit=a.limit, tag=a.tag,
                      model=model, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
