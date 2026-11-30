"""starts_choice, the judge step: the account's latest batches at OpenRouter, newest first (free: it only reads).

    python starts_choice/scripts/judge/batches.py --exp judge_starts_all_v3.yaml [--limit N]

For a judge run that stopped with a submission whose id never came back (batches.jsonl holds its `submitting` row
without a `submitted` one): if a batch of that time and size is listed here, the service took it; if none is, continue
the run with --drop-unconfirmed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from shared_core.common.config import use_experiment

from starts_choice.judge.pipeline import account_batches

EXPERIMENT = "starts_choice"


def main(argv=None) -> list[dict]:
    """``argv``: the command line (None: sys.argv). Prints and returns the batches."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="the judge experiment file (its timeouts are used)")
    ap.add_argument("--limit", type=int, default=20, help="how many of the latest batches (default 20)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    batches = account_batches(a.exp, a.limit)
    for b in batches:
        made = datetime.fromtimestamp(b.get("created_at") or 0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"{b.get('id')}  {made}  {b.get('status')}  {b.get('request_counts')}  {b.get('model')}")
    return batches


if __name__ == "__main__":
    main()
