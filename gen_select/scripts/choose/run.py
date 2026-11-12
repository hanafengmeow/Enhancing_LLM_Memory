"""gen-select Step 3b, choose: all the model's own distinct candidates of a Step 2 run (lists or names), numbered, the
model chooses by generation (gen_select/src/gen_select/choose/). GPU.

    python gen_select/scripts/choose/run.py --exp choose_<what>.yaml
    python gen_select/scripts/choose/run.py --exp choose_<a>.yaml --exp choose_<b>.yaml   several runs, the model loaded once
"""

from __future__ import annotations

import argparse

from gen_select.choose.pipeline import run_choose_many
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, action="append",
                    help="an experiment file (path, or its name in gen_select/config/experiments/); given several times: "
                         "the runs one after another, the model loaded once")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's (with one --exp only)")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_choose_many(args.exp, tag=args.tag, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
