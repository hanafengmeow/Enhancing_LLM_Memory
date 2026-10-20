"""Back up run folders (their files in git included) to the private Hugging Face dataset repository
(docs/offsite_data.md).

    python scripts/offsite/backup.py --runs REF [REF ...]                 upload them, list them in data/offsite.csv, commit
    python scripts/offsite/backup.py --all [--exclude GLOB ...]           every run folder, minus the excluded ones
    python scripts/offsite/backup.py --list (--runs ... | --all ...)      only print what would be backed up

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
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--runs", nargs="+", help="the runs to back up")
    which.add_argument("--all", action="store_true", help="every run folder under data/runs/")
    ap.add_argument("--exclude", nargs="+", default=[], help="globs of run references left out, e.g. 'vectors/caa/*_v3_pilot_*'")
    ap.add_argument("--list", action="store_true", help="only print what would be backed up; upload nothing")
    ap.add_argument("--no-commit", action="store_true", help="do not commit data/offsite.csv")
    a = ap.parse_args()
    return run_backup(None if a.all else a.runs, a.exclude, a.list, a.no_commit)


if __name__ == "__main__":
    sys.exit(main())
