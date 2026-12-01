"""starts_choice, the choose step (starts_choice/src/starts_choice/choose/; GPU): one numbered question a paper over all
its options (the lists run's), in up to 4 orders; the answers as written and the raw read-outs.

    python starts_choice/scripts/choose/run.py --exp choose_starts_all_v3.yaml [--shard I/N] [--limit N] [--tag T]

It needs the complete lists run the experiment file names (its row files here: core's fetch.py brings them from the
backup). On the cluster it runs through the shared launcher (starts_choice/jobs/). The same command on a complete run
does nothing.
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

from starts_choice.choose.pipeline import run_choose

EXPERIMENT = "starts_choice"


def main(argv=None, model=None, tokenizer=None):
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'. Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--shard", metavar="I/N", default=None,
                    help="shard I of N: papers I-1, I-1+N, ... of the input files, into the run <tag>-s<I>of<N>")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN: the smoke test)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_choose(a.exp, shard=parse_shard(a.shard) if a.shard else None, limit=a.limit, tag=a.tag,
                      model=model, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
