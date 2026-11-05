"""analysis first_name (CPU): how far the true first author is from the first name the model writes, and the chain
question on the greedy answers (analysis/src/analysis/first_name/).

    python analysis/scripts/first_name/run.py --exp first_name_<what>.yaml
"""

from __future__ import annotations

import argparse

from analysis.first_name.pipeline import run_first_name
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
    run_first_name(args.exp, tag=args.tag, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
