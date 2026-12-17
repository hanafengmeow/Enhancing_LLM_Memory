"""starts_choice, the recognize step (starts_choice/src/starts_choice/recognize/; GPU): the model recognises its own
candidate names of one bound people pool, by scheme A (binary) or B (comparative); every raw measurement stored.

    python starts_choice/scripts/recognize/run.py --exp recognize_binary_v1.yaml --model qwen3-32b --k 8 \
        [--shard I/N] [--limit N] [--accept-code-change REASON]

It needs the complete people run the experiment file's pools table names for the model and K, and its lists run (their
row files here: core's fetch.py brings them from the backup). On the cluster it runs through the shared launcher
(starts_choice/jobs/). The same command on a complete run does nothing; on a stopped run it resumes.
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

from starts_choice.recognize.pipeline import run_recognize

EXPERIMENT = "starts_choice"


def main(argv=None, model=None, tokenizer=None):
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'. Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--model", required=True, help="a key of core/config/models.yaml with a pool in the file's pools table")
    ap.add_argument("--k", type=int, required=True, help="the forced starts the pool was built from (8, 16 or 32)")
    ap.add_argument("--shard", metavar="I/N", default=None,
                    help="shard I of N: papers I-1, I-1+N, ... of the input files, into the run <tag>-s<I>of<N>")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN: the smoke test)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run whose code changed in files that cannot change the rows it holds (recorded)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_recognize(a.exp, a.model, a.k, shard=parse_shard(a.shard) if a.shard else None, limit=a.limit,
                         accept_code_change=a.accept_code_change, model=model, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
