"""analysis final_answer (CPU): export the replies of the names question that a reader must read, in batches
(analysis/src/analysis/final_answer/). No run folder is written.

    python analysis/scripts/final_answer/export.py --exp final_answer_<what>.yaml
"""

from __future__ import annotations

import argparse

from analysis.final_answer.pipeline import run_export
from shared_core.common.config import use_experiment

EXPERIMENT = "analysis"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in analysis/config/experiments/)")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    run_export(args.exp)


if __name__ == "__main__":
    main()
