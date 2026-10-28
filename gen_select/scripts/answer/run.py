"""gen-select Step 1: the open question answered for every paper, as the experiment file says (``kind: sample``:
many sampled answers per paper; ``kind: greedy``: one greedy answer per paper). gen_select/src/gen_select/answer/.

    python gen_select/scripts/answer/run.py --exp answer_sample_t07_qwen.yaml
"""

from __future__ import annotations

import argparse

from gen_select.answer.pipeline import run_answer
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in gen_select/config/experiments/)")
    ap.add_argument("--limit", type=int, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_answer(args.exp, limit=args.limit, tag=args.tag, accept_code_change=args.accept_code_change)


if __name__ == "__main__":
    main()
