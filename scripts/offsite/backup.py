"""Back up runs' data that is not in git to the private Hugging Face dataset repository (docs/offsite_data.md).

    python scripts/offsite/backup.py --list                         what only this clone holds, every run
    python scripts/offsite/backup.py --list --runs REF [REF ...]    the same for some runs
    python scripts/offsite/backup.py --runs REF [REF ...]           upload them, list them in data/offsite.csv, commit

REF is a run reference below data/runs/: gap/2026-10-18_qwen3-32b_v3-candidates,
vectors/caa/2026-10-18_qwen3-32b_full_knr, steer/2026-10-18_qwen3-32b_full2_knr.shard1of4. On the cluster this runs
as a CPU job (scripts/cluster/submit.sh --gpu none ...; a login node never runs our Python).
"""
import argparse
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"        # job.sh sets 1 for every job; the backup must reach Hugging Face

from elm.common.offsite.transfer import run_backup  # noqa: E402  (after the line above, on purpose)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="the runs to back up (with --list: to look at)")
    ap.add_argument("--list", action="store_true", help="only print what only this clone holds; upload nothing")
    ap.add_argument("--no-commit", action="store_true", help="do not commit data/offsite.csv")
    a = ap.parse_args()
    return run_backup(a.runs, a.list, a.no_commit)


if __name__ == "__main__":
    sys.exit(main())
