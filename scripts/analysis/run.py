"""analysis (CPU; not a pipeline step): the tables of docs/discussions/analysis/README.md from a finished filter run,
or (E5) a partial look at a steer run still being written.

    .venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml
                                             [--filter-run filter/<run id>] [--compare-run filter/<run id>]
                                             [--entries A1 B2 ...] [--vectors-runs vectors/caa/<run id> ...]
                                             [--allow-partial] [--tag TAG] [--run-dir DIR]
    .venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_steer_partial_full2_knr.yaml
                                             [--steer-run steer/<run id>] [--shards N] [--tag TAG] [--run-dir DIR]

One csv per entry (a1.csv, ...), examples.md (raw answers of example papers), README.md and run.json (the runs read
and their files' sha256). An entry whose input is missing (no multiple choice yet, no noise file, no compare run) is
skipped with a note. --allow-partial reads a filter run that is still being written (a first look). --steer-run with
--shards N reads the N shard folders of a steer run (E5: the settings and cells finished in every shard; its metrics
and pool_layers come from the experiment file's grid). Output: data/runs/analysis/<date>_<model>_<tag>/. Flags
override the experiment file.
"""

from elm import cli
from elm.stages.analysis import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_exp_option(ap)
    ap.add_argument("--filter-run", default=None, help="the filter (measure) run to analyse, by run id (filter/<run id>)")
    ap.add_argument("--compare-run", default=None, help="the filter run A2 compares with, by run id")
    ap.add_argument("--vectors-runs", nargs="+", default=None, help="E4: the vectors runs whose tune states are read (vectors/caa/<run id> ...)")
    ap.add_argument("--steer-run", default=None, help="E5: the steer run being written, by its plain run id (steer/<run id>, no .shard suffix)")
    ap.add_argument("--shards", type=int, default=None, help="E5: the number of shard folders of the steer run (<run id>.shard<K>of<N>)")
    ap.add_argument("--entries", nargs="+", default=None, help="entry ids, e.g. A1 B2 D4 (default: all that read a filter run)")
    ap.add_argument("--allow-partial", action="store_true", default=None, help="read a filter run that is not complete yet")
    ap.add_argument("--tag", default=None, help='run name; the folder is <today>_<model>_<tag> (default "full"; E5: "steer-partial")')
    ap.add_argument("--run-dir", default=None, help="write into this folder")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "analysis", {"filter_run": "filter_run", "compare_run": "compare_run", "vectors_runs": "vectors_runs", "entries": "grid.entries",
                                           "allow_partial": "grid.allow_partial", "tag": "tag", "steer_run": "steer_run", "shards": "grid.shards",
                                           "metrics": "grid.metrics", "pool_layers": "grid.pool_layers"})
        pipeline.run_analysis(filter_run=o["filter_run"], compare_run=o["compare_run"], entries=o["entries"],
                              allow_partial=o["allow_partial"], vectors_runs=o["vectors_runs"], tag=o["tag"], run_dir=args.run_dir, experiment=o["experiment"],
                              steer_run=o["steer_run"], shards=o["shards"], metrics=o["metrics"], pool_layers=o["pool_layers"])


if __name__ == "__main__":
    main()
