"""Step 2 (vectors; GPU): the steering vectors of ONE method from the build papers of a split (plan v3 step 4).

    python scripts/vectors/build.py --exp config/experiments/vectors_v3_caa.yaml [--model qwen3-32b] [--tag TAG]
                                    [--run-dir DIR] [--split-tag v2] [--label-run label/<run id>]
                                    [--method c1|c2] [--compare-runs vectors/caa/<run id> ...] [--limit N]
                                    [--diffs-run vectors/caa/<run id>] [--no-checks | --checks-only]
                                    [--accept-code-change REASON]

For every build paper (the experiment's ``papers``: the build papers of ``groups``, known only by default, with
``group_column: group_tight`` the tightened known papers only, and ``bins`` for some citation bins only), the method's difference (c1: the 2-option multiple choice on the team-kind false
lists; c2: the open answer with the true list vs the same false teams) -> diffs_<method>.pt (resumable);
the tune papers' states -> states_tune.pt; the aggregations mean, wmean, median, pca and n label-shuffled
controls -> vectors_*.pt at unit length with manifest.csv (natural norms); typical_norm.csv; checks.csv.
The experiment file, the split, the label run (the split's own) and the compared runs (the same split)
are checked before the model is loaded. Output: data/runs/vectors/caa/<date>_<model>_<tag>/ (c1) or
data/runs/vectors/open_answer/... (c2). Flags override the experiment file.

--diffs-run (or diffs_run: in the experiment) reads the differences, false lists and typical norm of another
vectors run of the same split, method and settings instead of computing them (no model; the GPU pass done once for
the largest paper combination). grid.checks false keeps no tune states and writes no checks.csv.

The model is loaded only for what the run folder lacks (differences, states, typical_norm.csv): a re-run whose
tensors are complete loads none and only rebuilds what is missing after them. The checks (20 minutes and more of
CPU work on 2,840 papers) can leave the GPU job: --no-checks stops after the vectors and the typical norm (run.json
status partial), --checks-only refuses to load a model and finishes such a run; scripts/cluster/submit.sh
--checks-job submits the pair (the GPU job, then a CPU job on partition short).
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
    ap.add_argument("--diffs-run", default=None, help="a vectors run whose differences this run reads instead of computing them (no model)")
    part = ap.add_mutually_exclusive_group()
    part.add_argument("--no-checks", action="store_true", help="stop after the vectors and the typical norm (status partial): the GPU job of submit.sh --checks-job")
    part.add_argument("--checks-only", action="store_true", help="no model: the checks and the report of a run whose tensors are complete (the CPU job of submit.sh --checks-job)")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "vectors", {"model": "model", "tag": "tag", "split_tag": "split", "label_run": "label_run",
                                          "limit": "papers.limit", "papers": "papers", "compare_runs": "vectors_runs",
                                          "grid": "grid", "diffs_run": "diffs_run"},
                        defaults={"split_tag": "v2"})
        pipeline.run_vectors(args.method, model=o["model"], tag=o["tag"], run_dir=args.run_dir, split_tag=o["split_tag"],
                             label_run=o["label_run"], limit=o["limit"], experiment=o["experiment"],
                             compare_runs=o["compare_runs"], grid=o["grid"], papers=o["papers"],
                             checks_only=args.checks_only, no_checks=args.no_checks, accept_code_change=args.accept_code_change,
                             diffs_run=o["diffs_run"])


if __name__ == "__main__":
    main()
