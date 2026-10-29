"""gen-select Step 3, select: the model's own top lists of a Step 2 run as a multiple-choice question
(gen_select/src/gen_select/select/). GPU.

    python gen_select/scripts/select/run.py --exp select_<what>.yaml
"""

from __future__ import annotations

import argparse

from gen_select.select.pipeline import run_select
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in gen_select/config/experiments/)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_select(args.exp, tag=args.tag, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
