"""analysis score (CPU): the answers of a method and the same model's greedy answer, scored by the same steps
(analysis/src/analysis/score/).

    python analysis/scripts/score/run.py --exp score_<what>.yaml
"""

from __future__ import annotations

import argparse

from analysis.score.pipeline import run_score
from shared_core.common.config import use_experiment

EXPERIMENT = "analysis"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in analysis/config/experiments/)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_score(args.exp, tag=args.tag, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
