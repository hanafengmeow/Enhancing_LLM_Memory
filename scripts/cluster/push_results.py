"""Commit and push run results from the cluster clone (src/elm/common/git/publish.py; docs/cluster_explorer.md e).

    python scripts/cluster/push_results.py --job [--label TEXT]   the end of job.sh: the runs listed in $ELM_JOB_RUNS
    python scripts/cluster/push_results.py --sync                 the laptop, or on the cluster a CPU job
                                                                  (scripts/cluster/sync.sh submits it); never a login
                                                                  node, which kills our Python (2026-10-15): submit.sh
                                                                  uses plain git there. Jobs may be queued or running
    python scripts/cluster/push_results.py --unfinished           job.sh: print the runs listed in $ELM_JOB_RUNS
                                                                  that are not complete, one per line (none: all are)

The clone is the one whose data/ the runs are in (config.data_root(): $ELM_DATA_ROOT inside a job, whose code runs
from its snapshot ~/elm_jobs/<job id>; else this project).

Exit status: 0 pushed (or nothing to push; --unfinished: always), 3 committed in this clone but not pushed (the
next submit.sh pushes it with plain git, or sync.sh; after --sync the clone is rebased onto GitHub's main, so its
code is GitHub's), 1 error (nothing was pushed; the message says why).

Light on purpose: it imports only common/ (settings, run cards, git through subprocess), never torch, transformers
or pandas (tests/scripts/cluster/test_push_results.py checks it), and data/INDEX.md is rebuilt from the run.json
files alone.
"""
import argparse
import os
import signal
import sys

from elm.common import index, runs
from elm.common.git import publish
from elm.common.config import data_root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", action="store_true", help="commit this job's complete runs; push if a fast-forward")
    mode.add_argument("--sync", action="store_true", help="commit every complete run, rebase onto origin/main, push")
    mode.add_argument("--unfinished", action="store_true", help="print the job's runs that are not complete")
    ap.add_argument("--runs-file", default=os.environ.get(runs.JOB_RUNS_ENV), help="--job, --unfinished: the job's list of runs")
    ap.add_argument("--label", default="", help="--job: added to the commit message, e.g. the job name and id")
    ap.add_argument("--keep-index", action="store_true",
                    help="--job, --sync: keep data/INDEX.md as committed instead of rebuilding it from this clone's runs "
                         "(a clone that holds none of CAA's runs: the platform's ELM_CAA_INDEX=keep, AICR)")
    a = ap.parse_args()
    repo = data_root()            # the main clone: in a job the code runs from its snapshot, the results live here
    if a.unfinished:
        for ref, why in publish.unfinished(repo, publish.job_refs(a.runs_file)):
            print(f"{ref}: {why}")
        return 0
    # A time limit, scancel or job.sh's timeout sends SIGTERM: leave through SystemExit, so the lock in .git/ is
    # released and an unfinished rebase is aborted (the finally and except blocks of common/git/publish.py run).
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    rebuild = index.keep_committed_index if a.keep_index else index.rebuild_index
    try:
        if a.job:
            out = publish.publish_job(repo, publish.job_refs(a.runs_file), rebuild, label=a.label)
        else:
            out = publish.sync(repo, rebuild)
    except publish.PublishError as e:
        print(f"push_results: {e}", file=sys.stderr)
        return 1
    print(publish.describe(out))
    return 0 if out["pushed"] else publish.NOT_PUSHED


if __name__ == "__main__":
    sys.exit(main())
