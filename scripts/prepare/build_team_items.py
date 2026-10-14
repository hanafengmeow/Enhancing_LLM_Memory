"""Step 0 (prepare; laptop, CPU): the "team" multiple-choice items and the fast-score candidates of plan v3.

    .venv/bin/python scripts/prepare/build_team_items.py [--limit N] [--out-dir DIR]

Reads data/prepared/papers_9108.csv and writes data/prepared/mc_team.jsonl (one item per paper: the true
author list and the author lists of three other papers, every name "initial. surname", with the four
orders in which the question is asked) and data/prepared/candidates.jsonl (20 lists per paper for the
fast score), then prints a short report. The pool of sources is always every paper; --limit N builds the
items of N papers only (evenly spaced through the bins; a test) and --out-dir writes somewhere else than
data/prepared/ (a test). data/prepared/ is rebuilt only on purpose (.claude/rules/data.md).
"""

from elm import cli
from elm.stages.prepare import team_items


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="items for N papers only, evenly spaced through the list (a test); the pool stays complete")
    ap.add_argument("--out-dir", default=None, help="write here instead of data/prepared/ (a test)")
    args = ap.parse_args()
    team_items.write_team_items(limit=args.limit, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
