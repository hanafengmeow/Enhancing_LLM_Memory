"""Step 1.5 (gap; GPU): the unsteered log-probability of candidate author lists as answers to the
open question.

    python scripts/gap/run.py [--exp config/experiments/<file>.yaml] [--model qwen3-32b] [--tag TAG]
                              [--run-dir DIR] [--filter-run filter/<run id>] [--limit N] [--batch-size 8]
                              [--split-tag v1] [--answers-run filter/<run id>] [--splits build tune test already_right]

Two paths. With --filter-run (or filter_run: in the experiment file, plan v3: config/experiments/
gap_v3_candidates.yaml) the CANDIDATES path runs: for every paper of data/prepared/candidates.jsonl
(--limit N: N papers evenly spaced), the true list, 19 real teams, each true author alone and the
model's own first name (from that filter run) are scored per token and per name; no split is needed.
Without it the old path runs: the true list against the model's own answer for the papers of the
split groups (--split-tag, --splits, --answers-run).

Before anything is loaded, the upstream run (the filter run, or the split and its source run) is
checked: it exists, is complete, and used the same model. Output: data/runs/gap/<date>_<model>_<tag>/
(candidate_logp.jsonl or logprobs.jsonl, bin_table.csv, run.json, README.md). Resumable: the same
command continues the run. Flags override the experiment file.
"""

from elm import cli
from elm.stages.gap import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help='default "full", or "smoke<N>" with --limit N')
    ap.add_argument("--filter-run", default=None,
                    help="candidates path: the filter (measure) run whose open answers give the model's own first name")
    ap.add_argument("--answers-run", default=None, help="old path: the filter run whose answers are scored (default: the split's source run)")
    ap.add_argument("--splits", nargs="+", default=None, help=f"old path: which split groups (default: {' '.join(pipeline.DEFAULT_SPLITS)})")
    ap.add_argument("--batch-size", type=int, default=None, help="candidates (or continuations) per forward pass (default: base.yaml gap.batch_size)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "gap", {"model": "model", "tag": "tag", "split_tag": "split", "answers_run": "answers_run",
                                      "filter_run": "filter_run", "limit": "papers.limit", "splits": "papers.splits",
                                      "batch_size": "grid.batch_size"},
                        defaults={"split_tag": "v1", "splits": list(pipeline.DEFAULT_SPLITS)})
        pipeline.run_gap(model=o["model"], tag=o["tag"], run_dir=args.run_dir, split_tag=o["split_tag"], limit=o["limit"],
                         splits=o["splits"], answers_run=o["answers_run"], batch_size=o["batch_size"],
                         experiment=o["experiment"], filter_run=o["filter_run"])


if __name__ == "__main__":
    main()
