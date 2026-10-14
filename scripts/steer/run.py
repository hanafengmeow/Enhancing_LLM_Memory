"""Step 3 (steer; GPU; plan v3 steps 5-8): every setting of a grid applied while the model answers the open
question, with the baseline and the controls in the same job.

    python scripts/steer/run.py --exp config/experiments/steer_v3_screen_a.yaml [--mode score|first_name|answers]
                                [--vectors-runs vectors/caa/<id> vectors/open_answer/<id>] [--from-run steer/<id>]
                                [--filter-run filter/<id>] [--layers every_4th|all|0 4 8] [--alphas 0.04 0.08]
                                [--positions p1_and_generated ...] [--model qwen3-32b] [--tag TAG] [--run-dir DIR]
                                [--split-tag v2] [--limit N] [--score-only]

Modes: score (the fast score of the 20 candidate lists, screens A and B), first_name (the first name
generated, S3), answers (full answers with the metric panel, tune and test). --score-only means --mode
score. The grid (methods, aggregations, layers, alphas, positions, signs, controls, keep rule) and the
papers (parts x groups with limits) come from the experiment file; flags override it. A run named with
--from-run continues the settings that run kept. The vectors runs, the split and the other upstream
runs are checked first. Output: data/runs/steer/<date>_<model>_<tag>/ (grid.json, the mode's rows
file, summary_<mode>.csv, kept_settings.json, run.json, README.md). Resumable.
"""

from elm import cli
from elm.stages.steer import pipeline
from elm.stages.steer.results import MODES, SCORE


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help="default: the mode, e.g. score")
    ap.add_argument("--mode", default=None, choices=list(MODES), help="what is measured (default: the experiment's grid.mode)")
    ap.add_argument("--score-only", action="store_true", help="the same as --mode score")
    ap.add_argument("--vectors-runs", nargs="+", default=None, help="the vectors runs, one per method (vectors/caa/<id> ...)")
    ap.add_argument("--from-run", default=None, help="the steer run whose kept settings this run continues (steer/<id>)")
    ap.add_argument("--filter-run", default=None, help="the filter run with the model's own first names (score mode)")
    ap.add_argument("--layers", nargs="+", default=None, help='e.g. every_4th, all, or "0 4 8"')
    ap.add_argument("--alphas", nargs="+", type=float, default=None, help="explicit alphas (fractions of the typical norm)")
    ap.add_argument("--positions", nargs="+", default=None, help="position modes (llm/hooks.py)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "steer", {"model": "model", "tag": "tag", "split_tag": "split", "vectors_runs": "vectors_runs",
                                        "from_run": "from_run", "filter_run": "filter_run", "limit": "papers.limit",
                                        "papers": "papers", "grid": "grid", "mode": "grid.mode"},
                        defaults={"split_tag": "v2"})
        grid = {k: v for k, v in (o["grid"] or {}).items() if k not in ("mode", "keep")}
        layers = args.layers[0] if args.layers and len(args.layers) == 1 and not args.layers[0].isdigit() else args.layers
        for key, value in (("layers", layers), ("alphas", args.alphas), ("positions", args.positions)):
            if value is not None:
                grid[key] = value
        mode = SCORE if args.score_only else (o["mode"] or SCORE)
        pipeline.run_steer(mode, o["vectors_runs"], model=o["model"], tag=o["tag"], run_dir=args.run_dir,
                           split_tag=o["split_tag"], papers=o["papers"], grid=grid, keep=(o["grid"] or {}).get("keep"),
                           from_run=o["from_run"], filter_run=o["filter_run"], limit=o["limit"], experiment=o["experiment"])


if __name__ == "__main__":
    main()
