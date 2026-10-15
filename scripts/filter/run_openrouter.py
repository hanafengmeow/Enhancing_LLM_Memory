"""Step 1 (filter) via OpenRouter (laptop, no GPU): the old path (the MC modes of the 10/5 runs, one
question at a time) on hosted models. Costs money; no plan-v3 stage accepts its output.

    python scripts/filter/run_openrouter.py --models qwen3-8b qwen3-14b qwen3-32b \
        [--exp config/experiments/<file>.yaml] [--limit N] [--tag TAG] [--run-dir DIR]
        [--workers 8] [--no-resume] [--mc-modes MODE ...] [--n-shuffles K]

Models are names from config/models.yaml (their openrouter_id is asked). Needs
OPENROUTER_API_KEY in PROJECT/.env (see .env.example). The script first lists
the matching model ids on OpenRouter so a wrong id is caught before any paid call.

Each model gets one run folder: data/runs/filter/<date>_<model>_<tag>/
(tag = "full", or "smoke<N>" with --limit N). Running the same command again
on the same day continues the run; to continue a run from an earlier day use
--run-dir (one model only). A run folder is never reused for different
settings: the script stops and asks for a new --tag. Every response is cached
in data/cache/filter/, so re-running is free. At the end the raw responses of
the run are packed into <run folder>/raw.tar.gz.
"""

from elm import cli
from elm.stages.filter import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_exp_option(ap)
    ap.add_argument("--models", nargs="+", default=None, help="model names from config/models.yaml, e.g. qwen3-32b")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only N papers, evenly spaced through the list (low, middle and high citation bins)")
    ap.add_argument("--tag", default=None, help='name of the run (default: "full", or "smoke<N>" with --limit N)')
    ap.add_argument("--run-dir", default=None, help="continue this existing run folder (only with ONE model)")
    ap.add_argument("--workers", type=int, default=None, help="parallel requests (default 8)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--mc-modes", nargs="+", default=None,
                    help="only these MC modes (default: all of prepare.mc_modes in base.yaml)")
    ap.add_argument("--n-shuffles", type=int, default=None, help="shuffles per MC question (default: base.yaml filter.n_shuffles)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "filter", {"models": "model", "tag": "tag", "limit": "papers.limit", "workers": "grid.workers",
                                         "mc_modes": "grid.mc_modes", "n_shuffles": "grid.n_shuffles"},
                        defaults={"workers": 8}, backend="openrouter")
        models = [o["models"]] if isinstance(o["models"], str) else o["models"]
        pipeline.run_openrouter(models, limit=o["limit"], tag=o["tag"], run_dir=args.run_dir, workers=o["workers"],
                                resume=not args.no_resume, modes=o["mc_modes"], n_shuffles=o["n_shuffles"],
                                experiment=o["experiment"])


if __name__ == "__main__":
    main()
