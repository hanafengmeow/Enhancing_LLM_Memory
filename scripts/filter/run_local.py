"""Step 1 (filter; GPU): ask every paper the open question and the multiple choice with a locally loaded
model (the original weights), then summarise the run.

    python scripts/filter/run_local.py [--exp config/experiments/<file>.yaml] [--model qwen3-32b]
                                       [--limit N] [--tag TAG] [--run-dir DIR] [--no-resume]
                                       [--kinds team team_b coauthor] [--orders 4] [--batch-size 8] [--mc-batch-size 32]
                                       [--noise-rerun 400] [--noise-batch-size 1] [--mass-check-orders 256] [--top-tokens 5]
    python scripts/filter/run_local.py --old-path [--exp config/experiments/filter_cluster_full.yaml]
                                       [--mc-modes MODE ...] [--n-shuffles K] [--model ...] [--limit N] [--tag TAG] ...
    python scripts/filter/run_local.py --exp ... --shard K/N        # measure path: papers K, K+N, ... (N jobs at once)
    python scripts/filter/run_local.py --exp ... --merge-shards N   # then: merge the N shard folders (CPU, no model)

By default the MEASURE path of plan v3 runs (config/experiments/filter_v3_measure.yaml): the open question
in batches of --batch-size, scored with the metric panel; the multiple choice of each kind (--kinds,
default team) in its stored orders (--orders, default all four) in batches of --mc-batch-size; then
--noise-rerun papers answered again at --noise-batch-size. A mean letter mass below base.yaml
label.letter_mass_min over a kind's first --mass-check-orders orders stops the run; each multiple-choice
row keeps the --top-tokens most probable next tokens. The defaults of these six options are base.yaml
filter.measure. The label and gap stages read the run's output.

--old-path runs the OLD path of the 10/5 runs instead (the MC modes of --mc-modes, --n-shuffles times,
one question at a time; about 7.5 h for all papers on an H200). It is kept only for their record: no
plan-v3 stage accepts its output. Each path refuses the other's options.

Results go to one run folder: data/runs/filter/<date>_<model>_<tag>/
(tag = "full", or "smoke<N>" with --limit N). Running the same command again
on the same day continues the run (a run that is already complete is reported and left alone). To continue a run from an earlier day,
give its folder with --run-dir. A run folder is never reused for different
settings: the script stops and asks for a new --tag. Flags override the
experiment file.

Shards (measure path only): --shard K/N runs papers K, K+N, K+2N, ... of the list (after --limit) into
data/runs/filter/<date>_<model>_<tag>.shard<K>of<N>/, re-answers its share of the noise papers and checks the letter
mass on its own rows; the N shard jobs run at the same time (scripts/cluster/submit.sh --shards N). Then the same
command with --merge-shards N (no model is loaded) merges the N complete shard folders into
data/runs/filter/<date>_<model>_<tag>/, the run every later stage reads (a shard folder is refused as an upstream).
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
    ap.add_argument("--old-path", action="store_true",
                    help="run the old path of the 10/5 runs (one question at a time; its output no plan-v3 stage accepts)")
    ap.add_argument("--kinds", nargs="+", default=None, help="measure path: the multiple-choice kinds to ask (team, team_b, coauthor; default team)")
    ap.add_argument("--orders", type=int, default=None, help="measure path: how many of the stored orders to ask (default: all four)")
    ap.add_argument("--batch-size", type=int, default=None, help="measure path: open-question prompts per generate call")
    ap.add_argument("--mc-batch-size", type=int, default=None, help="measure path: multiple-choice prompts per forward pass")
    ap.add_argument("--noise-rerun", type=int, default=None, help="measure path: papers answered again at another batch size (0 = none)")
    ap.add_argument("--noise-batch-size", type=int, default=None, help="measure path: the batch size of that re-run")
    ap.add_argument("--mass-check-orders", type=int, default=None,
                    help="measure path: the first orders of a kind whose mean letter mass is checked")
    ap.add_argument("--top-tokens", type=int, default=None, help="measure path: most probable next tokens kept per multiple-choice row")
    ap.add_argument("--mc-modes", nargs="+", default=None,
                    help="old path: only these MC modes (default: all of prepare.mc_modes in base.yaml)")
    ap.add_argument("--n-shuffles", type=int, default=None, help="old path: shuffles per MC question (default: base.yaml filter.n_shuffles)")
    cli.add_shard_options(ap)
    cli.add_code_change_option(ap)
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "filter", {"model": "model", "tag": "tag", "limit": "papers.limit",
                                         "mc_modes": "grid.mc_modes", "n_shuffles": "grid.n_shuffles",
                                         "kinds": "grid.kinds", "orders": "grid.orders", "batch_size": "grid.batch_size",
                                         "mc_batch_size": "grid.mc_batch_size", "noise_rerun": "grid.noise_rerun",
                                         "noise_batch_size": "grid.noise_batch_size",
                                         "mass_check_orders": "grid.mass_check_orders", "top_tokens": "grid.top_tokens"},
                        backend="local")
        pipeline.run_local(model=o["model"], limit=o["limit"], tag=o["tag"], run_dir=args.run_dir,
                           resume=not args.no_resume, experiment=o["experiment"], old_path=args.old_path,
                           kinds=o["kinds"], n_orders=o["orders"], batch_size=o["batch_size"],
                           mc_batch_size=o["mc_batch_size"], noise_rerun=o["noise_rerun"],
                           noise_batch_size=o["noise_batch_size"], mass_check_orders=o["mass_check_orders"],
                           top_tokens=o["top_tokens"], modes=o["mc_modes"], n_shuffles=o["n_shuffles"],
                           shard=args.shard, merge_shards=args.merge_shards, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
