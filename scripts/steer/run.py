"""Step 3 (steer; GPU): steer the open answer and measure the effect.

    python scripts/steer/run.py --vectors-run vectors/caa/<run id> [--exp config/experiments/<file>.yaml]
                                [--split tune|test|already_right] [--vectors NAME ...]
                                [--layers every_4th|all|0 4 8] [--alphas 1 2 4 8] [--positions all|generated_only]
                                [--model qwen3-32b] [--tag TAG] [--run-dir DIR] [--split-tag v1] [--limit N]
                                [--score-only]

--score-only is the fast layer screen: for every (vector, layer, alpha) only the log-probability of
the TRUE list under steering is computed (one forward pass per paper, nothing is generated), e.g.
--layers all --score-only; then generate answers only for the best layers. By default the vectors are
the CAA vectors and the controls of the run (open_names, "contrast B", only when named).

Sweep on the TUNE split first (default), then run the chosen (layer, alpha)
on the TEST split, e.g. --split test --layers 20 --alphas 4. The alpha-0
baseline is always included. Without --vectors the run uses the CAA vectors
and the random<k> controls of the vectors run (not every vector: open_names_*
only when named). The vectors run and the
split are checked first. Output: data/runs/steer/<date>_<model>_<tag>/
(steer_results.jsonl, comparison.csv, comparison_by_bin.csv, run.json,
README.md). Resumable. Flags override the experiment file.
"""

from elm import cli
from elm.stages.steer import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help="default: the split group, e.g. tune")
    ap.add_argument("--vectors-run", default=None, help="the vectors run (vectors/caa/<run id>)")
    ap.add_argument("--split", default=None, choices=list(pipeline.SPLIT_GROUPS), help="which split group (default tune)")
    ap.add_argument("--vectors", nargs="+", default=None,
                    help="vector names to try (default: the run's CAA vectors and controls; open_names_* only when named)")
    ap.add_argument("--layers", nargs="+", default=None, help='e.g. every_4th, all, or "0 4 8" (default: base.yaml steer.layers)')
    ap.add_argument("--alphas", nargs="+", type=float, default=None, help="default: base.yaml steer.alphas")
    ap.add_argument("--positions", default=None, choices=["all", "generated_only"], help="default: base.yaml steer.positions")
    ap.add_argument("--score-only", action="store_const", const=True, default=None,
                    help="fast layer screen: only log p(true list) under steering, no answers generated "
                         "(-> steer_scores.jsonl, layer_scores.csv); e.g. with --layers all")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "steer", {"model": "model", "tag": "tag", "split_tag": "split", "vectors_run": "vectors_run",
                                        "split": "papers.splits", "limit": "papers.limit", "vectors": "grid.vectors",
                                        "layers": "grid.layers", "alphas": "grid.alphas", "positions": "grid.positions",
                                        "score_only": "grid.score_only"},
                        defaults={"split_tag": "v1", "split": "tune", "score_only": False})
        pipeline.run_steer(o["vectors_run"], model=o["model"], split=o["split"], vectors=o["vectors"], layers=o["layers"],
                           alphas=o["alphas"], positions=o["positions"], tag=o["tag"], run_dir=args.run_dir,
                           split_tag=o["split_tag"], limit=o["limit"], experiment=o["experiment"],
                           score_only=bool(o["score_only"]))


if __name__ == "__main__":
    main()
