"""Step 1 (filter; GPU): ask every paper the MC questions and the open question with a locally
loaded model (the original weights), then group the papers.

    python scripts/filter/run_local.py [--exp config/experiments/<file>.yaml] [--model qwen3-32b]
                                       [--limit N] [--tag TAG] [--run-dir DIR] [--no-resume]
                                       [--mc-modes MODE ...] [--n-shuffles K]

Results go to one run folder: data/runs/filter/<date>_<model>_<tag>/
(tag = "full", or "smoke<N>" with --limit N). Running the same command again
on the same day continues the run. To continue a run from an earlier day,
give its folder with --run-dir. A run folder is never reused for different
settings: the script stops and asks for a new --tag. Flags override the
experiment file.
"""

from elm import cli
from elm.stages.filter import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_exp_option(ap)
    ap.add_argument("--model", default=None, help="a model name from config/models.yaml, e.g. qwen3-32b (default: base.yaml model.default)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only N papers, evenly spaced through the list (low, middle and high citation bins)")
    ap.add_argument("--tag", default=None, help='name of the run (default: "full", or "smoke<N>" with --limit N)')
    ap.add_argument("--run-dir", default=None, help="continue this existing run folder (instead of <today>_<model>_<tag>)")
    ap.add_argument("--no-resume", action="store_true", help="do not skip papers already in the output")
    ap.add_argument("--mc-modes", nargs="+", default=None,
                    help="only these MC modes (default: all of prepare.mc_modes in base.yaml)")
    ap.add_argument("--n-shuffles", type=int, default=None, help="shuffles per MC question (default: base.yaml filter.n_shuffles)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "filter", {"model": "model", "tag": "tag", "limit": "papers.limit",
                                         "mc_modes": "grid.mc_modes", "n_shuffles": "grid.n_shuffles"}, backend="local")
        pipeline.run_local(model=o["model"], limit=o["limit"], tag=o["tag"], run_dir=args.run_dir,
                           resume=not args.no_resume, modes=o["mc_modes"], n_shuffles=o["n_shuffles"],
                           experiment=o["experiment"])


if __name__ == "__main__":
    main()
