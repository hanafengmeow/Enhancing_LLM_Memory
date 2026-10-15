"""Step 2 (vectors; GPU): the steering vectors of ONE method from the build papers of a split (plan v3 step 4).

    python scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml [--model qwen3-32b] [--tag TAG]
                                    [--run-dir DIR] [--split-tag v2] [--label-run label/<run id>]
                                    [--method c1|c2] [--compare-runs vectors/caa/<run id> ...] [--limit N]

For every build target (the experiment's ``papers``: every target of the split's own group column, or
``group_column: group_tight`` for the tightened targets, and ``bins`` for some citation bins only), the method's difference (c1: the 2-option multiple choice on the team-kind false
lists; c2: the open answer with the true list vs the same false teams) -> diffs_<method>.pt (resumable);
the tune papers' states -> states_tune.pt; the aggregations mean, wmean, median, pca and n label-shuffled
controls -> vectors_*.pt at unit length with manifest.csv (natural norms); typical_norm.csv; checks.csv.
The experiment file, the split, the label run (the split's own) and the compared runs (the same split)
are checked before the model is loaded. Output: data/runs/vectors/caa/<date>_<model>_<tag>/ (c1) or
data/runs/vectors/open_answer/... (c2). Flags override the experiment file.
"""

from elm import cli
from elm.stages.vectors import pipeline
from elm.stages.vectors.methods import METHODS


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help='default "full", or "smoke<N>" with --limit N')
    ap.add_argument("--method", default=None, choices=list(METHODS), help="the method of this run (default: the grid's, else base.yaml vectors.method)")
    ap.add_argument("--label-run", default=None, help="the label run with the margins and outcomes (it must be the split's label run, the default)")
    ap.add_argument("--compare-runs", nargs="+", default=None, help="other vectors runs of the same split to compare with (cosines between methods)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "vectors", {"model": "model", "tag": "tag", "split_tag": "split", "label_run": "label_run",
                                          "limit": "papers.limit", "papers": "papers", "compare_runs": "vectors_runs",
                                          "grid": "grid"},
                        defaults={"split_tag": "v2"})
        pipeline.run_vectors(args.method, model=o["model"], tag=o["tag"], run_dir=args.run_dir, split_tag=o["split_tag"],
                             label_run=o["label_run"], limit=o["limit"], experiment=o["experiment"],
                             compare_runs=o["compare_runs"], grid=o["grid"], papers=o["papers"])


if __name__ == "__main__":
    main()
