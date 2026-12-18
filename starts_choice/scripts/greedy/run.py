"""starts_choice, the greedy step (starts_choice/src/starts_choice/greedy/; GPU): one greedy answer per paper, generated
on its own, with its token ids and their log probabilities, for every paper of the experiment's input files or of one
shard of them.

    python starts_choice/scripts/greedy/run.py --exp greedy_all_v3.yaml [--shard I/N] [--limit N] [--tag T]
        [--accept-code-change REASON]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

from starts_choice.greedy.pipeline import run_greedy

EXPERIMENT = "starts_choice"


def main(argv=None, model=None, tokenizer=None):
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'. Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--shard", metavar="I/N", default=None,
                    help="shard I of N: papers I-1, I-1+N, ... of the input files, into the run <tag>-s<I>of<N>")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN: the smoke test)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", metavar="REASON", default=None,
                    help="continue a cut run across a code change that can change rows in general; the reason is recorded")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_greedy(a.exp, shard=parse_shard(a.shard) if a.shard else None, limit=a.limit, tag=a.tag,
                      accept_code_change=a.accept_code_change, model=model, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
