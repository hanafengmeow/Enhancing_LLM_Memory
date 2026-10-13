"""Step 2 (vectors; GPU): build the steering vectors from the build papers of a split.

    python scripts/vectors/build.py [--exp config/experiments/<file>.yaml] [--model qwen3-32b] [--tag TAG]
                                    [--run-dir DIR] [--split-tag v1] [--answers-run filter/<run id>]
                                    [--variants one_swap all_swap] [--gap-run gap/<run id>] [--limit N]

The default methods are CAA (one_swap, all_swap). open_names ("contrast B") is not CAA: it is built
only when named, and only in a run of its own (--variants open_names --tag open_names).

For every contrast method, one difference vector per build paper ->
diffs_<variant>.pt (resumable); aggregated (mean, wmean, median, pca) ->
vectors_<variant>_<agg>.pt; plus random controls (vectors_random<k>.pt), the
old-style baseline (vectors_old_style.pt) and norms.csv. --gap-run names the
gap run whose margins weight the "wmean" vectors. The upstream runs are
checked first. Output: data/runs/vectors/caa/<date>_<model>_<tag>/ (CAA; a run of open_names alone goes
to data/runs/vectors/open_names/).
Flags override the experiment file.
"""

from elm import cli
from elm.stages.vectors import pipeline
from elm.stages.vectors.methods import CAA_METHODS, OTHER_METHODS


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_gpu_options(ap, tag_help='default "full", or "smoke<N>" with --limit N')
    ap.add_argument("--answers-run", default=None, help="the filter run with the open answers (default: the split's source run)")
    ap.add_argument("--variants", nargs="+", default=None,
                    help=f"contrast methods (default: base.yaml vectors.variants = the CAA methods {tuple(CAA_METHODS)}; "
                         f"not CAA, only in a run of their own: {tuple(OTHER_METHODS)})")
    ap.add_argument("--gap-run", "--logprob-run", dest="gap_run", default=None,
                    help="gap run (gap/<run id>); its margins weight the wmean vectors")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "vectors", {"model": "model", "tag": "tag", "split_tag": "split", "answers_run": "answers_run",
                                          "gap_run": "gap_run", "limit": "papers.limit", "variants": "grid.variants"},
                        defaults={"split_tag": "v1"})
        pipeline.run_vectors(model=o["model"], tag=o["tag"], run_dir=args.run_dir, split_tag=o["split_tag"],
                             variants=o["variants"], gap_run=o["gap_run"], limit=o["limit"],
                             answers_run=o["answers_run"], experiment=o["experiment"])


if __name__ == "__main__":
    main()
