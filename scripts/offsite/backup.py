"""Back up run folders (their files in git included) and the rest of data/ that git holds to the private Hugging
Face dataset repository (docs/offsite_data.md).

    python scripts/offsite/backup.py --runs REF [REF ...]                 upload them, list them in data/offsite.csv, commit
    python scripts/offsite/backup.py --all [--exclude GLOB ...]           every complete run and part of data/, minus the excluded
    python scripts/offsite/backup.py --runs-file ~/elm_logs/runs_<job>.txt   the complete runs a job wrote (submit.sh queues
                                                                          this after every GPU job: docs/offsite_data.md)
    python scripts/offsite/backup.py --list (--runs ... | --all ...)      only print what would be backed up

REF is a run reference below data/runs/ (gap/2026-10-18_qwen3-32b_v3-candidates,
steer/2026-10-18_qwen3-32b_full2_knr.shard1of4: a run that is not complete is backed up, as a snapshot, only when
named here) or a part of data/: data/prepared, data/external, data/splits/v3,
data/_top (the files directly in data/). On the cluster this runs as a CPU job (scripts/cluster/submit.sh --gpu none
...; a login node never runs our Python). One backup runs at a time (the claim offsite-backup, common/claims.py): a
second one waits up to 30 minutes for the first, then exits with status 2 having uploaded and written nothing.
"""
import argparse
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"        # job.sh sets 1 for every job; the backup must reach Hugging Face

from elm.common.offsite.transfer import run_backup  # noqa: E402  (after the line above, on purpose)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--runs", nargs="+", help="the targets to back up: run references or parts of data/")
    which.add_argument("--all", action="store_true", help="every complete run and every part of data/ in git")
    which.add_argument("--runs-file", help="a job's list of the runs it wrote ($ELM_JOB_RUNS): its complete runs")
    ap.add_argument("--exclude", nargs="+", default=[], help="globs of run references left out, e.g. 'vectors/caa/*_v3_pilot_*'")
    ap.add_argument("--list", action="store_true", help="only print what would be backed up; upload nothing")
    ap.add_argument("--no-commit", action="store_true", help="do not commit data/offsite.csv")
    a = ap.parse_args()
    return run_backup(None if (a.all or a.runs_file) else a.runs, a.exclude, a.list, a.no_commit, a.runs_file)


if __name__ == "__main__":
    sys.exit(main())
