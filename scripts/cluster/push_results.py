"""Commit and push run results from the cluster clone (src/elm/common/publish.py; docs/cluster.md e).

    python scripts/cluster/push_results.py --job [--label TEXT]   the end of job.sh: the runs listed in $ELM_JOB_RUNS
    python scripts/cluster/push_results.py --sync                 a login node with no job of ours queued or
                                                                  running (submit.sh runs it first), or the laptop

Exit status: 0 pushed (or nothing to push), 3 committed in this clone but not pushed (the next --sync
pushes it), 1 error (nothing was pushed; the message says why).
"""
import argparse
import os
import signal
import sys

from elm.common import publish, runs
from elm.common.config import ROOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", action="store_true", help="commit this job's complete runs; push if a fast-forward")
    mode.add_argument("--sync", action="store_true", help="commit every complete run, rebase onto origin/main, push")
    ap.add_argument("--runs-file", default=os.environ.get(runs.JOB_RUNS_ENV), help="--job: the job's list of runs")
    ap.add_argument("--label", default="", help="--job: added to the commit message, e.g. the job name and id")
    a = ap.parse_args()
    # A time limit, scancel or job.sh's timeout sends SIGTERM: leave through SystemExit, so the lock in .git/ is
    # released and an unfinished rebase is aborted (the finally and except blocks of common/publish.py run).
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    try:
        if a.job:
            out = publish.publish_job(ROOT, publish.job_refs(a.runs_file), runs.rebuild_index, label=a.label)
        else:
            out = publish.sync(ROOT, runs.rebuild_index)
    except publish.PublishError as e:
        print(f"push_results: {e}", file=sys.stderr)
        return 1
    print(publish.describe(out))
    return 0 if out["pushed"] else publish.NOT_PUSHED


if __name__ == "__main__":
    sys.exit(main())
