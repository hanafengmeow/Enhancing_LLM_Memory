"""gen-select Step 4, the sampling statistics (CPU): the greedy answers and each sample run scored with the prior work's
metrics; per paper (a) the mean per answer, (b) the pooled list of k answers, (c) the best of k; means per citation bin
with bootstrap intervals; the figures (gen_select/src/gen_select/evaluate/).

    python gen_select/scripts/evaluate/run.py --exp evaluate_<what>.yaml --workers 10
"""

from __future__ import annotations

import argparse

from gen_select.evaluate.pipeline import run_evaluate
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in gen_select/config/experiments/)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    ap.add_argument("--workers", type=int, default=1, help="processes that score papers (the results do not depend on it)")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_evaluate(args.exp, tag=args.tag, workers=args.workers, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
