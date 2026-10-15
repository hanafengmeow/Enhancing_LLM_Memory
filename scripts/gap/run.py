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
the experiment file. The stage reads no split, so it has no --split-tag.

Shards: --shard K/N scores papers K, K+N, K+2N, ... of the list (after --limit) into
data/runs/gap/<date>_<model>_<tag>.shard<K>of<N>/; the N shard jobs run at the same time (scripts/cluster/submit.sh
--shards N). Then the same command with --merge-shards N (no model is loaded) merges the N complete shard folders
into data/runs/gap/<date>_<model>_<tag>/, the run the label stage reads (a shard folder is refused as an upstream).
"""

from elm import cli
from elm.stages.gap import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help='default "full", or "smoke<N>" with --limit N', split=False)
    ap.add_argument("--filter-run", default=None,
                    help="the filter (measure) run whose open answers give the model's own first name, by run id")
    ap.add_argument("--batch-size", type=int, default=None, help="candidates per forward pass (default: base.yaml gap.batch_size)")
    cli.add_shard_options(ap)
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "gap", {"model": "model", "tag": "tag", "filter_run": "filter_run", "limit": "papers.limit",
                                      "batch_size": "grid.batch_size"})
        pipeline.run_gap(model=o["model"], tag=o["tag"], run_dir=args.run_dir, filter_run=o["filter_run"], limit=o["limit"],
                         batch_size=o["batch_size"], experiment=o["experiment"], shard=args.shard,
                         merge_shards=args.merge_shards, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
