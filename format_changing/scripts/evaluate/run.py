"""format_changing evaluate step CLI: CPU scoring, transitions, contrasts, and cross-model aggregation.

    python format_changing/scripts/evaluate/run.py --exp evaluate_paper_qwen3_32b.yaml
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from format_changing.evaluate.pipeline import run_evaluate

EXPERIMENT = "format_changing"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment YAML name in format_changing/config/experiments/ or path")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_evaluate(a.exp)


if __name__ == "__main__":
    main()
