"""Label (CPU; plan v3 step 2): recall level, multiple-choice outcome and group for every paper of a
filter run, with the fast-score margins when a gap run is given.

    python scripts/label/make.py --filter-run filter/<run id> [--gap-run gap/<run id>] [--tag full]

Thresholds: config/base.yaml -> label. Writes data/runs/label/<date>_<model>_<tag>/
(paper_labels.csv, bin_table.csv, rules.yaml, run.json with the checks, README.md); the model is
the filter run's. A finished run is never rewritten: new thresholds need a new tag.
"""

from elm import cli
from elm.stages.label import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--filter-run", required=True, help="the filter run, by run id: filter/<run id>")
    ap.add_argument("--gap-run", default=None, help="the gap run with the candidate log p, by run id: gap/<run id> (optional)")
    ap.add_argument("--tag", default=None, help='run name; the folder is <today>_<model>_<tag> (default "full")')
    args = ap.parse_args()
    with cli.clean_exit():
        pipeline.make(args.filter_run, gap_run=args.gap_run, tag=args.tag)


if __name__ == "__main__":
    main()
