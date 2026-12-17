"""analysis score (CPU): the answers of a method and the same model's greedy answer, scored by the same steps
(analysis/src/analysis/score/).

    python analysis/scripts/score/run.py --exp score_<what>.yaml
    python analysis/scripts/score/run.py --exp score_recognition_v1.yaml --model qwen3-32b \
        --select-run select/<date>_qwen3-32b_<tag> --papers test   (one file for every model, select run and part;
                                                                    recorded in run.json)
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
    ap.add_argument("--model", help="a key of models.yaml instead of the experiment file's model")
    ap.add_argument("--select-run", metavar="REF", help="the select run a recognition_select source reads (select/<run>)")
    ap.add_argument("--papers", choices=("build", "tune", "test"), help="the part of split v3 scored instead of the file's")
    ap.add_argument("--accept-code-change", metavar="REASON",
                    help="continue a run although files that can change its rows changed (recorded in run.json)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_score(args.exp, tag=args.tag, accept_code_change=args.accept_code_change, model=args.model, select_run=args.select_run,
              papers=args.papers)


if __name__ == "__main__":
    main()
