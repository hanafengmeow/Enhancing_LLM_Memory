"""Step 1 (filter; GPU): ask every paper the MC questions and the open question with a locally
loaded model (the original weights), then summarise the run.

    python scripts/filter/run_local.py [--exp config/experiments/<file>.yaml] [--model qwen3-32b]
                                       [--limit N] [--tag TAG] [--run-dir DIR] [--no-resume]
                                       [--mc-modes MODE ...] [--n-shuffles K]
                                       [--kinds team team_b coauthor] [--orders 4] [--batch-size 8] [--mc-batch-size 32]
                                       [--noise-rerun 400] [--noise-batch-size 1]

Two paths. With --kinds (or grid.kinds in the experiment file, plan v3: config/experiments/
filter_v3_measure.yaml) the MEASURE path runs: the open question in batches of --batch-size, scored
with the metric panel; the multiple choice of each kind in its stored orders (--orders, default all
four) in batches of --mc-batch-size; then --noise-rerun papers answered again at --noise-batch-size.
Without it the old path runs (the MC modes of --mc-modes, --n-shuffles times, one question at a time).

Results go to one run folder: data/runs/filter/<date>_<model>_<tag>/
(tag = "full", or "smoke<N>" with --limit N). Running the same command again
on the same day continues the run (a run that is already complete is reported and left alone). To continue a run from an earlier day,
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
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only N papers (N >= 1), evenly spaced through the list (low, middle and high citation bins)")
    ap.add_argument("--tag", default=None, help='name of the run (default: "full", or "smoke<N>" with --limit N)')
    ap.add_argument("--run-dir", default=None, help="continue this existing run folder (instead of <today>_<model>_<tag>)")
    ap.add_argument("--no-resume", action="store_true", help="do not skip what is already in the output (measure path: refused when the run folder already holds result rows, which would be written twice)")
    ap.add_argument("--mc-modes", nargs="+", default=None,
                    help="old path: only these MC modes (default: all of prepare.mc_modes in base.yaml)")
    ap.add_argument("--n-shuffles", type=int, default=None, help="old path: shuffles per MC question (default: base.yaml filter.n_shuffles)")
    ap.add_argument("--kinds", nargs="+", default=None, help="measure path: the multiple-choice kinds to ask (team, team_b, coauthor)")
    ap.add_argument("--orders", type=int, default=None, help="measure path: how many of the stored orders to ask (default: all four)")
    ap.add_argument("--batch-size", type=int, default=None, help="measure path: open-question prompts per generate call")
    ap.add_argument("--mc-batch-size", type=int, default=None, help="measure path: multiple-choice prompts per forward pass")
    ap.add_argument("--noise-rerun", type=int, default=None, help="measure path: papers answered again at another batch size (0 = none)")
    ap.add_argument("--noise-batch-size", type=int, default=None, help="measure path: the batch size of that re-run (default 1)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "filter", {"model": "model", "tag": "tag", "limit": "papers.limit",
                                         "mc_modes": "grid.mc_modes", "n_shuffles": "grid.n_shuffles",
                                         "kinds": "grid.kinds", "orders": "grid.orders", "batch_size": "grid.batch_size",
                                         "mc_batch_size": "grid.mc_batch_size", "noise_rerun": "grid.noise_rerun",
                                         "noise_batch_size": "grid.noise_batch_size"}, backend="local")
        pipeline.run_local(model=o["model"], limit=o["limit"], tag=o["tag"], run_dir=args.run_dir,
                           resume=not args.no_resume, modes=o["mc_modes"], n_shuffles=o["n_shuffles"],
                           experiment=o["experiment"], kinds=o["kinds"], n_orders=o["orders"],
                           batch_size=o["batch_size"], mc_batch_size=o["mc_batch_size"],
                           noise_rerun=o["noise_rerun"], noise_batch_size=o["noise_batch_size"])


if __name__ == "__main__":
    main()
