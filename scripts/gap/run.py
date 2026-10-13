"""Step 1.5 (gap; GPU): log-probability of the TRUE author list (and of the model's own answer)
for every paper of the chosen split groups.

    python scripts/gap/run.py [--exp config/experiments/<file>.yaml] [--model qwen3-32b] [--tag TAG]
                              [--run-dir DIR] [--split-tag v1] [--answers-run filter/<run id>]
                              [--limit N] [--splits build tune test already_right] [--batch-size 8]

Before anything is loaded, the split and the filter run with the answers are
checked (they exist, are complete, and used the same model). Output:
data/runs/gap/<date>_<model>_<tag>/ (logprobs.jsonl, bin_table.csv, run.json,
README.md). Resumable: the same command continues the run. Flags override the
experiment file.
"""

from elm import cli
from elm.stages.gap import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help='default "full", or "smoke<N>" with --limit N')
    ap.add_argument("--answers-run", default=None, help="the filter run whose answers are scored (default: the split's source run)")
    ap.add_argument("--splits", nargs="+", default=None, help=f"which split groups (default: {' '.join(pipeline.DEFAULT_SPLITS)})")
    ap.add_argument("--batch-size", type=int, default=None, help="continuations per forward pass (default: base.yaml gap.batch_size)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "gap", {"model": "model", "tag": "tag", "split_tag": "split", "answers_run": "answers_run",
                                      "limit": "papers.limit", "splits": "papers.splits", "batch_size": "grid.batch_size"},
                        defaults={"split_tag": "v1", "splits": list(pipeline.DEFAULT_SPLITS)})
        pipeline.run_gap(model=o["model"], tag=o["tag"], run_dir=args.run_dir, split_tag=o["split_tag"], limit=o["limit"],
                         splits=o["splits"], answers_run=o["answers_run"], batch_size=o["batch_size"],
                         experiment=o["experiment"])


if __name__ == "__main__":
    main()
