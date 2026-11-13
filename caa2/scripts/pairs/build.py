"""Build the pairs file of CAA-2 (caa2/docs/designdoc.md Step 1), CPU only:

    python caa2/scripts/pairs/build.py --exp pairs_build_v3.yaml [--limit N] [--tag T] [--accept-code-change REASON]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from caa2.pairs.pipeline import run_pairs

EXPERIMENT = "caa2"


def main(argv=None, tokenizer=None) -> None:
    """``argv``: the command line (None: sys.argv); ``tokenizer``: the tests' (None: the model's, loaded)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in caa2/config/experiments/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)                                 # the core reads and writes caa2/data/
    run_pairs(a.exp, limit=a.limit, tag=a.tag, accept_code_change=a.accept_code_change, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
