"""Commit and push one experiment's run results from the cluster clone (shared_core/common/git/publish.py;
docs/cluster_explorer.md e). The shared launcher (scripts/cluster/) calls it for an experiment's jobs; CAA's runs
go through scripts/cluster/push_results.py.

    python core/scripts/push_results.py --experiment NAME --job [--label TEXT]   the end of job.sh: the runs listed in
                                                                  $ELM_JOB_RUNS
    python core/scripts/push_results.py --experiment NAME --sync  the laptop, or on the cluster a CPU job; never a login
                                                                  node, which kills our Python (2026-10-15)
    python core/scripts/push_results.py --experiment NAME --commit   sync.sh: commit the experiment's complete runs and
                                                                  its offsite.csv, no fetch, rebase or push (the root's
                                                                  sync then pushes every commit once)
    python core/scripts/push_results.py --experiment NAME --unfinished   job.sh: print the runs listed in $ELM_JOB_RUNS
                                                                  that are not complete, one per line (none: all are)

The clone is the one whose <NAME>/data/ the runs are in (config.data_root(): $CORE_DATA_ROOT = <the clone>/<NAME>
inside a job, whose code runs from its snapshot ~/elm_jobs/<job id>; else this repository's <NAME>/).

Exit status: 0 pushed (or nothing to push; --unfinished and --commit: always), 3 committed in this clone but not
pushed (the next submit.sh pushes it with plain git, or sync.sh; after --sync the clone is rebased onto GitHub's
main, so its code is GitHub's), 1 error (nothing was pushed; the message says why).

Light on purpose: it imports only shared_core.common (settings, run cards, git through subprocess), never torch,
transformers or pandas (core/tests/scripts/test_push_results.py checks it). An experiment keeps no runs index.
"""
import argparse
import os
import signal
import sys

from shared_core.common import config, runs
from shared_core.common.git import publish


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", action="store_true", help="commit this job's complete runs; push if a fast-forward")
    mode.add_argument("--sync", action="store_true", help="commit every complete run, rebase onto origin/main, push")
    mode.add_argument("--commit", action="store_true", help="commit every complete run of the experiment; no rebase, no push (sync.sh)")
    mode.add_argument("--unfinished", action="store_true", help="print the job's runs that are not complete")
    ap.add_argument("--runs-file", default=os.environ.get(runs.JOB_RUNS_ENV), help="--job, --unfinished: the job's list of runs")
    ap.add_argument("--label", default="", help="--job: added to the commit message, e.g. the job name and id")
    ap.add_argument("--experiment", required=True, help="the experiment folder whose data/ is published, e.g. gen_select")
    a = ap.parse_args()
    config.use_experiment(a.experiment)
    repo = config.data_root().parent   # the main clone: in a job the code runs from its snapshot, the results live here
    if a.unfinished:
        for ref, why in publish.unfinished(repo, publish.job_refs(a.runs_file)):
            print(f"{ref}: {why}")
        return 0
    # A time limit, scancel or job.sh's timeout sends SIGTERM: leave through SystemExit, so the lock in .git/ is
    # released and an unfinished rebase is aborted (the finally and except blocks of common/git/publish.py run).
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    try:
        if a.job:
            out = publish.publish_job(repo, publish.job_refs(a.runs_file), label=a.label)
        elif a.commit:
            out = publish.commit_results(repo)
        else:
            out = publish.sync(repo)
    except publish.PublishError as e:
        print(f"push_results: {e}", file=sys.stderr)
        return 1
    print(publish.describe(out))
    return 0 if out["pushed"] or a.commit else publish.NOT_PUSHED


if __name__ == "__main__":
    sys.exit(main())
