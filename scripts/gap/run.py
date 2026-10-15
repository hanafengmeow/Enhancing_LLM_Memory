"""Step 1.5 (gap; GPU): the unsteered log-probability of candidate author lists as answers to the open
question.

    python scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml [--filter-run filter/<run id>]
                              [--model qwen3-32b] [--tag TAG] [--run-dir DIR] [--limit N] [--batch-size 16]

For every paper of data/prepared/candidates.jsonl (--limit N: N papers evenly spaced), the true list, 19
real teams, each true author alone and the model's own first name (from the filter run named by
--filter-run, or filter_run: in the experiment file) are scored per token and per name; no split is needed.

Before anything is loaded, the experiment file's keys, the filter run (exists, complete, same model), the
prepared files and the run folder (its settings, code commit and upstream runs) are checked. Output:
data/runs/gap/<date>_<model>_<tag>/ (candidate_logp.jsonl, bin_table.csv, run.json, README.md). Resumable:
the same command continues the run; a complete run with the same settings is left as it is. Flags override
the experiment file. The stage reads no split: --split-tag is refused.
"""

from elm import cli
from elm.stages.gap import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help='default "full", or "smoke<N>" with --limit N')
    ap.add_argument("--filter-run", default=None,
                    help="the filter (measure) run whose open answers give the model's own first name, by run id")
    ap.add_argument("--batch-size", type=int, default=None, help="candidates per forward pass (default: base.yaml gap.batch_size)")
    args = ap.parse_args()
    if args.split_tag is not None:
        ap.error("--split-tag: the gap stage reads no split (it scores every paper of data/prepared/candidates.jsonl)")
    with cli.clean_exit():
        o = cli.options(args, "gap", {"model": "model", "tag": "tag", "filter_run": "filter_run", "limit": "papers.limit",
                                      "batch_size": "grid.batch_size"})
        pipeline.run_gap(model=o["model"], tag=o["tag"], run_dir=args.run_dir, filter_run=o["filter_run"], limit=o["limit"],
                         batch_size=o["batch_size"], experiment=o["experiment"])


if __name__ == "__main__":
    main()
