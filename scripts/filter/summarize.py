"""Step 1 (filter; CPU): group the papers of a run and print the per-bin table.

    python scripts/filter/summarize.py [--run-dir DIR]

Without --run-dir every run folder in data/runs/filter/ is summarised.
Writes paper_groups.csv and bin_table.csv into the run folder and refreshes
its run.json, its README.md and its row in data/INDEX.md.
"""

from elm import cli
from elm.stages.filter import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--run-dir", default=None, help="one run folder (default: all runs)")
    args = ap.parse_args()
    pipeline.summarize(args.run_dir)


if __name__ == "__main__":
    main()
