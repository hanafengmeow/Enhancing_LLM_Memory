"""Step 1 (filter; CPU): summarise a run and print the per-bin table.

    python scripts/filter/summarize.py [--run-dir DIR] [--rebuild-check]

Without --run-dir every run folder in data/runs/filter/ is summarised.
Writes bin_table.csv (an old-path run: also paper_groups.csv) into the run folder and refreshes
its run.json, its README.md and its row in data/INDEX.md -- for a run that is
still in progress. A finished run (run.json says complete) is never rewritten:
it is skipped (all runs) or refused (--run-dir). --rebuild-check writes
nothing into the run: it rebuilds the summaries and the README in a temporary
folder and prints whether they are byte-identical to the run's files (the
refactor check of .claude/rules/done.md).
"""

from elm import cli
from elm.stages.filter import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--run-dir", default=None, help="one run folder (default: all runs)")
    ap.add_argument("--rebuild-check", action="store_true",
                    help="rebuild the summaries in a temporary folder and compare them byte for byte; the run is not touched")
    args = ap.parse_args()
    with cli.clean_exit():
        pipeline.summarize(args.run_dir, compare_rebuild=args.rebuild_check)


if __name__ == "__main__":
    main()
