"""Step 0 (prepare; laptop, CPU): the "team" multiple-choice items, their second draw and the fast-score
candidates of plan v3.

    .venv/bin/python scripts/prepare/build_team_items.py [--limit N] [--out-dir DIR] [--rebuild-check]

Reads data/prepared/papers_9108.csv and writes data/prepared/mc_team.jsonl (one item per paper: the true
author list and the author lists of three other papers, every name "initial. surname", with the four
orders in which the question is asked), data/prepared/candidates.jsonl (20 lists per paper for the fast
score) and data/prepared/mc_team_b.jsonl (for a seeded sample of papers stratified by citation bin,
base.yaml -> prepare.second_draw: a second, independent draw of the three false lists, never the first
draw's sources or lists; the label stage reports how far the pass label agrees between the draws), then
prints a short report. The pool of sources is always every paper; --limit N builds the items of N papers
only (evenly spaced through the bins; a test; the second draw samples from those N) and --out-dir writes
somewhere else than data/prepared/ (a test). data/prepared/ is rebuilt only on purpose (.claude/rules/data.md).

--rebuild-check writes nothing into data/prepared/ (or --out-dir): it builds the same files in a temporary
folder and prints whether each one is byte-identical (sha256) to the file there; a file that differs ends
the script with exit code 1 (the refactor check of .claude/rules/done.md).
"""

from elm import cli
from elm.stages.prepare import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="items for N papers only, evenly spaced through the list (a test); the pool stays complete")
    ap.add_argument("--out-dir", default=None, help="write here instead of data/prepared/ (a test)")
    ap.add_argument("--rebuild-check", action="store_true",
                    help="build into a temporary folder and compare byte for byte with the files in data/prepared/ "
                         "(or --out-dir), which are not touched")
    args = ap.parse_args()
    pipeline.build_team_questions(limit=args.limit, out_dir=args.out_dir, rebuild_check=args.rebuild_check)


if __name__ == "__main__":
    main()
