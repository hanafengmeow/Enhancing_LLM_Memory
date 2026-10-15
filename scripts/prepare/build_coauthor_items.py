"""Step 0 (prepare; laptop, CPU): the "coauthor" multiple-choice items of plan v3.

    .venv/bin/python scripts/prepare/build_coauthor_items.py [--limit N] [--out-dir DIR] [--rebuild-check]

Reads data/prepared/papers_9108.csv and data/prepared/coauthors.jsonl (unpack coauthors.jsonl.gz first:
`gunzip -k data/prepared/coauthors.jsonl.gz`) and writes data/prepared/mc_coauthor.jsonl: per paper the
true author list and three lists with one position replaced by real co-authors of the first author
(stages/prepare/coauthor_items.py), then prints a report. About two minutes for all papers.

--rebuild-check writes nothing into data/prepared/ (or --out-dir): it builds the file in a temporary folder
and prints whether it is byte-identical (sha256) to the file there; a difference ends the script with exit
code 1 (the refactor check of .claude/rules/done.md).
"""

from elm import cli
from elm.stages.prepare import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--limit", type=int, default=None, help="only N papers, evenly spaced (a quick check)")
    ap.add_argument("--out-dir", default=None, help="write here instead of data/prepared/")
    ap.add_argument("--rebuild-check", action="store_true",
                    help="build into a temporary folder and compare byte for byte with the file in data/prepared/ "
                         "(or --out-dir), which is not touched")
    args = ap.parse_args()
    pipeline.build_coauthor_questions(limit=args.limit, out_dir=args.out_dir, rebuild_check=args.rebuild_check)


if __name__ == "__main__":
    main()
