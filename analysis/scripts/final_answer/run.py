"""analysis final_answer (CPU): check the readers' label files against the export and write the run
(analysis/src/analysis/final_answer/).

    python analysis/scripts/final_answer/run.py --exp final_answer_<what>.yaml
"""

from __future__ import annotations

import argparse

from analysis.final_answer.pipeline import run_labels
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
    run_labels(args.exp, tag=args.tag, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
