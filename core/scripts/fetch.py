"""Fetch one experiment's data that is not in git from the private Hugging Face dataset repository back to where the
code reads it (docs/offsite_data.md). A file already here is never replaced.

    python core/scripts/fetch.py --experiment NAME --runs REF [REF ...]   e.g. select/2026-10-28_qwen3-32b_small, NAME/data/inputs
    python core/scripts/fetch.py --experiment NAME --all                  everything listed in <NAME>/data/offsite.csv

Exit status 0, or 1 when a file here differs from the backup (it is left as it is; the message names it).
"""
import argparse
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"        # job.sh sets 1 for every job; the fetch must reach Hugging Face

from shared_core.common.config import use_experiment  # noqa: E402
from shared_core.common.offsite.transfer import run_fetch  # noqa: E402  (after the line above, on purpose)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--runs", nargs="+", help="the targets to fetch: run references or parts of <NAME>/data/")
    which.add_argument("--all", action="store_true", help="everything in <NAME>/data/offsite.csv")
    ap.add_argument("--experiment", required=True, help="the experiment folder whose data/ is fetched")
    a = ap.parse_args()
    use_experiment(a.experiment)
    return run_fetch(None if a.all else a.runs)


if __name__ == "__main__":
    sys.exit(main())
