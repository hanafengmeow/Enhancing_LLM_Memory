"""Step 0 (prepare; laptop, network): fetch the co-authors of every first author from Semantic
Scholar, for the collaborator_swap MC mode.

    .venv/bin/python scripts/prepare/fetch_collaborators.py [--limit N] [--interval SECONDS]

Uses the old team's CollaboratorIndex (read-only import). Two API calls per
author. Every answer is cached in data/prepared/collaborators_cache/ (one small
JSON file per author), so the script is RESUMABLE: stop it any time and run it
again. An author whose calls failed (rate limit, network) is NOT cached and is
tried again on the next run.

API key: optional. Put `S2_API_KEY=...` in PROJECT/.env (or the environment).
Without a key Semantic Scholar answers slowly and often refuses (HTTP 429).
Ask for a free key: https://www.semanticscholar.org/product/api#api-key-form
"""

from elm import cli
from elm.stages.prepare import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="only N papers, evenly spaced through the list (the same papers as "
                         "--limit N of the filter scripts)")
    ap.add_argument("--interval", type=float, default=None,
                    help="seconds between API calls (default: 1.1 with a key, 3.0 without)")
    ap.add_argument("--max-fail-streak", type=int, default=15,
                    help="stop after this many authors in a row fail (the API is refusing us)")
    args = ap.parse_args()
    pipeline.fetch_collaborators(limit=args.limit, interval=args.interval, max_fail_streak=args.max_fail_streak)


if __name__ == "__main__":
    main()
