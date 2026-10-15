"""Step 3 (steer; GPU; plan v3 steps 5-8): every setting of a grid applied while the model answers the open
question, with the baseline and the controls in the same job.

    python scripts/steer/run.py --exp config/experiments/steer_v3_screen_a.yaml [--mode score|first_name|answers]
                                [--vectors-runs vectors/caa/<id> vectors/open_answer/<id>] [--from-run steer/<id>]
                                [--filter-run filter/<id>] [--layers every_4th|all|0 4 8] [--alphas 0.04 0.08]
                                [--positions p1_and_generated ...] [--model qwen3-32b] [--tag TAG] [--run-dir DIR]
                                [--split-tag v2] [--limit N]

Modes: score (the fast score of the 20 candidate lists, screens A and B), first_name (the first name
generated, S3), answers (full answers with the metric panel, tune and test). The grid (mode, methods,
aggregations, layers, alphas, positions, signs, controls, keep rule), the papers (parts x groups with limits)
and, for the test part, the pre-registration file (prereg) come from the experiment file; flags override
it. A run named with --from-run continues the settings that run kept. Everything that needs no model (the
experiment's keys, the vectors runs, the split, the run continued, the test guard, the run folder) is checked
before the model is loaded. Output: data/runs/steer/<date>_<model>_<tag>/ (grid.json, the mode's rows file,
summary_<mode>.csv, kept_settings.json, run.json, README.md). Resumable.

Shards (any mode): --shard K/N runs every setting on papers K, K+N, K+2N, ... of the chosen papers (after parts,
groups and --limit) into data/runs/steer/<date>_<model>_<tag>.shard<K>of<N>/; the N shard jobs run at the same
time (scripts/cluster/submit.sh --shards N). Then the same command with --merge-shards N (no model is loaded)
merges the N complete shard folders into data/runs/steer/<date>_<model>_<tag>/ and writes its summaries on all the
papers (the keep rule is applied there, not per shard); a shard folder is refused as an upstream.
"""

from elm import cli
from elm.stages.steer import pipeline
from elm.stages.steer.results import MODES


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help="default: the mode, e.g. score")
    ap.add_argument("--mode", default=None, choices=list(MODES), help="what is measured (default: the grid's mode, else base.yaml steer.mode)")
    ap.add_argument("--vectors-runs", nargs="+", default=None, help="the vectors runs, one per method (vectors/caa/<id> ...)")
    ap.add_argument("--from-run", default=None, help="the steer run whose kept settings this run continues (steer/<id>)")
    ap.add_argument("--filter-run", default=None, help="the filter run with the model's own first names (score mode)")
    ap.add_argument("--layers", nargs="+", default=None, help='e.g. every_4th, all, or "0 4 8"')
    ap.add_argument("--alphas", nargs="+", type=float, default=None, help="explicit alphas (fractions of the typical norm)")
    ap.add_argument("--positions", nargs="+", default=None, help="position modes (llm/hooks.py)")
    cli.add_shard_options(ap)
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "steer", {"model": "model", "tag": "tag", "split_tag": "split", "vectors_runs": "vectors_runs",
                                        "from_run": "from_run", "filter_run": "filter_run", "limit": "papers.limit",
                                        "papers": "papers", "grid": "grid", "prereg": "prereg"},
                        defaults={"split_tag": "v2"})
        pipeline.run_steer(args.mode, o["vectors_runs"], model=o["model"], tag=o["tag"], run_dir=args.run_dir,
                           split_tag=o["split_tag"], papers=o["papers"], grid=o["grid"], from_run=o["from_run"],
                           filter_run=o["filter_run"], limit=o["limit"], experiment=o["experiment"], prereg=o["prereg"],
                           layers=args.layers, alphas=args.alphas, positions=args.positions, shard=args.shard,
                           merge_shards=args.merge_shards, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
