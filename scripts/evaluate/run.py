"""Step 4 (evaluate; CPU; plan v3 step 9): the statistics of steer runs made with full answers.

    python scripts/evaluate/run.py --exp config/experiments/evaluate_v3_test.yaml [--steer-runs steer/<id> ...]
                                   [--label-run label/<id>] [--split-tag v2] [--prereg docs/discussions/caa/prereg.md]
                                   [--tag TAG] [--run-dir DIR]

Per condition and group: the metric panel means, paired permutation tests against the baseline and
against each control, the rank among the controls, the shares of papers helped and hurt, the curves
over citation bins, the leakage variant and the chance-corrected M. The sha256 of the pre-registration
file is recorded in run.json. Output: data/runs/evaluate/<date>_<model>_<tag>/ (tests.csv, groups.csv,
bins.csv, papers.csv, run.json, README.md). Flags override the experiment file.
"""

from elm import cli
from elm.stages.evaluate import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    cli.add_exp_option(ap)
    ap.add_argument("--steer-runs", nargs="+", default=None, help="the steer runs to evaluate (steer/<run id> ...)")
    ap.add_argument("--label-run", default=None, help="the label run with the groups (label/<run id>)")
    ap.add_argument("--split-tag", default=None, help="which split: data/splits/<name>/ (default v2)")
    ap.add_argument("--prereg", default=None, help="the pre-registration file whose sha256 is recorded")
    ap.add_argument("--tag", default=None, help='run name; the folder is <today>_<model>_<tag> (default "full")')
    ap.add_argument("--run-dir", default=None, help="write into this folder")
    args = ap.parse_args()
    with cli.clean_exit():
        o = cli.options(args, "evaluate", {"steer_runs": "steer_runs", "label_run": "label_run", "split_tag": "split",
                                           "prereg": "prereg", "tag": "tag", "grid": "grid"},
                        defaults={"split_tag": "v2"})
        if not o["steer_runs"] or not o["label_run"]:
            raise SystemExit("name the steer runs and the label run (--steer-runs, --label-run, or the experiment file)")
        pipeline.run_evaluate(o["steer_runs"], o["label_run"], split_tag=o["split_tag"], prereg=o["prereg"], tag=o["tag"],
                              run_dir=args.run_dir, grid=o["grid"], experiment=o["experiment"])


if __name__ == "__main__":
    main()
