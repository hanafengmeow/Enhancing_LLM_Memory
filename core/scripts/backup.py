"""Back up one experiment's run folders (their files in git included) and the rest of its data/ that git holds to the
private Hugging Face dataset repository, the same one as CAA's backup, under the <NAME>/data/ paths
(docs/offsite_data.md; CAA's own data/ goes through scripts/offsite/backup.py).

    python core/scripts/backup.py --experiment NAME --runs REF [REF ...]   upload them, list them in <NAME>/data/offsite.csv, commit
    python core/scripts/backup.py --experiment NAME --all [--exclude GLOB ...]   every complete run and part of <NAME>/data/
    python core/scripts/backup.py --experiment NAME --runs-file ~/elm_logs/runs_<job>.txt   the complete runs a job wrote
    python core/scripts/backup.py --experiment NAME --list (--runs ... | --all ...)   only print what would be backed up

REF is a run reference below <NAME>/data/runs/ (select/2026-10-28_qwen3-32b_small: a run that is not complete is backed
up, as a snapshot, only when named here) or a part of <NAME>/data/: <NAME>/data/inputs (the copied inputs, file by
file) or <NAME>/data/_top (the files directly in <NAME>/data/). On the cluster this runs as a CPU job (a login node
never runs our Python). One backup runs at a time, CAA's included (the same claim offsite-backup, common/claims.py): a
second one waits up to 30 minutes for the first, then exits with status 2 having uploaded and written nothing.
"""
import argparse
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"        # job.sh sets 1 for every job; the backup must reach Hugging Face

from shared_core.common.config import use_experiment  # noqa: E402
from shared_core.common.offsite.transfer import run_backup  # noqa: E402  (after the line above, on purpose)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--runs", nargs="+", help="the targets to back up: run references or parts of <NAME>/data/")
    which.add_argument("--all", action="store_true", help="every complete run and every part of <NAME>/data/ in git")
    which.add_argument("--runs-file", help="a job's list of the runs it wrote ($ELM_JOB_RUNS): its complete runs")
    ap.add_argument("--exclude", nargs="+", default=[], help="globs of run references left out, e.g. 'vectors/caa/*_v3_pilot_*'")
    ap.add_argument("--list", action="store_true", help="only print what would be backed up; upload nothing")
    ap.add_argument("--no-commit", action="store_true", help="do not commit <NAME>/data/offsite.csv")
    ap.add_argument("--experiment", required=True, help="the experiment folder whose data/ is backed up")
    a = ap.parse_args()
    use_experiment(a.experiment)
    return run_backup(None if (a.all or a.runs_file) else a.runs, a.exclude, a.list, a.no_commit, a.runs_file)


if __name__ == "__main__":
    sys.exit(main())
