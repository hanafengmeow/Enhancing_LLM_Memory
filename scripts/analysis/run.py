"""analysis (CPU; not a pipeline step): the tables of docs/discussions/analysis/README.md from a finished filter run,
or (E5) a partial look at a steer run still being written.

    .venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_v3_step1.yaml
                                             [--filter-run filter/<run id>] [--compare-run filter/<run id>]
                                             [--entries A1 B2 ...] [--vectors-runs vectors/caa/<run id> ...]
                                             [--allow-partial] [--tag TAG] [--run-dir DIR]
    .venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_steer_partial_full2_knr_both.yaml
                                             [--tag TAG] [--run-dir DIR]                     (E5: several runs, steer_runs)
    .venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_steer_partial_full2_knr_h200.yaml
                                             [--steer-run steer/<run id> --shards N] [--tag TAG] [--run-dir DIR]   (E5: one run)
    .venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_recall_states.yaml
                                             [--limit N] [--cpu-only] [--states-run analysis/<run id>] [--split-tag NAME]
                                             [--batch-size B] [--accept-code-change REASON] [--tag TAG] [--run-dir DIR]
                                                                                                        (E6: a GPU run)

One csv per entry (a1.csv, ...), examples.md (raw answers of example papers), README.md and run.json (the runs read
and their files' sha256). An entry whose input is missing (no multiple choice yet, no noise file, no compare run) is
skipped with a note. --allow-partial reads a filter run that is still being written (a first look). The experiment
file's steer_runs (a list of {run, shards}), or --steer-run with --shards N for one run, reads the N shard folders of
each steer run (E5: the settings and cells finished in every shard, every effect with its bootstrap interval, the
figures of the effect by layer; its metrics and pool_layers come from the experiment file's grid). E6 (grid.entries [E6]) loads the filter run's model and reads
its states at the names of its own mixed answers (recall_states/): --limit N reads N mixed answers (a smoke test),
--cpu-only reruns the probes from the stored states without a model, --states-run reads a finished E6 run's states,
--accept-code-change REASON continues the CPU part of a run whose states are stored across a code change that cannot
touch them (recorded in run.json and the README; refused when no states are stored).
Output: data/runs/analysis/<date>_<model>_<tag>/. Flags override the experiment file.
"""

from elm import cli
from elm.stages.analysis import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_exp_option(ap)
    ap.add_argument("--filter-run", default=None, help="the filter (measure) run to analyse, by run id (filter/<run id>)")
    ap.add_argument("--compare-run", default=None, help="the filter run A2 compares with, by run id")
    ap.add_argument("--vectors-runs", nargs="+", default=None, help="E4, E7: the vectors runs read (vectors/caa/<run id> ...; E4 their tune states, E7 their differences and real vectors)")
    ap.add_argument("--recall-states-run", default=None, help="E7: the finished E6 run whose hidden states are read (analysis/<run id>)")
    ap.add_argument("--steer-run", default=None, help="E5: the steer run being written, by its plain run id (steer/<run id>, no .shard suffix)")
    ap.add_argument("--shards", type=int, default=None, help="E5: the number of shard folders of the steer run (<run id>.shard<K>of<N>)")
    ap.add_argument("--entries", nargs="+", default=None, help="entry ids, e.g. A1 B2 D4 (default: all that read a filter run)")
    ap.add_argument("--allow-partial", action="store_true", default=None, help="read a filter run that is not complete yet")
    ap.add_argument("--tag", default=None, help='run name; the folder is <today>_<model>_<tag> (default "full"; E5: "steer-partial"; E6 with --limit: smoke<N>)')
    ap.add_argument("--run-dir", default=None, help="write into this folder")
    ap.add_argument("--split-tag", default=None, help="E6: the split whose parts and groups name the papers (data/splits/<name>/)")
    ap.add_argument("--limit", type=int, default=None, help="E6 smoke test: only N mixed answers, evenly spaced")
    ap.add_argument("--batch-size", type=int, default=None, help="E6: teacher-forced rows per forward pass")
    ap.add_argument("--cpu-only", action="store_true", default=False, help="E6: the probes from the stored states; refuse to load a model")
    ap.add_argument("--states-run", default=None, help="E6: a finished E6 run whose states are read instead of loading the model (analysis/<run id>)")
    cli.add_code_change_option(ap)
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "analysis", {"filter_run": "filter_run", "compare_run": "compare_run", "vectors_runs": "vectors_runs", "recall_states_run": "recall_states_run", "entries": "grid.entries",
                                           "allow_partial": "grid.allow_partial", "tag": "tag", "steer_run": "steer_run", "shards": "grid.shards", "steer_runs": "steer_runs",
                                           "metrics": "grid.metrics", "pool_layers": "grid.pool_layers", "split_tag": "split", "parts": "papers.parts",
                                           "groups": "papers.groups", "limit": "papers.limit",
                                           **{k: f"grid.{k}" for k in pipeline.RECALL_OPTIONS}})
        pipeline.run_analysis(filter_run=o["filter_run"], compare_run=o["compare_run"], entries=o["entries"],
                              allow_partial=o["allow_partial"], vectors_runs=o["vectors_runs"], recall_states_run=o["recall_states_run"], tag=o["tag"], run_dir=args.run_dir, experiment=o["experiment"],
                              steer_run=o["steer_run"], shards=o["shards"], steer_runs=o["steer_runs"], metrics=o["metrics"], pool_layers=o["pool_layers"],
                              split_tag=o["split_tag"], parts=o["parts"], groups=o["groups"], limit=o["limit"],
                              recall={k: o[k] for k in pipeline.RECALL_OPTIONS}, cpu_only=args.cpu_only, states_run=args.states_run,
                              accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
