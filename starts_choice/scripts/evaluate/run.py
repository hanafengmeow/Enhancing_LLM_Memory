"""starts_choice, the evaluate step (starts_choice/src/starts_choice/evaluate/; CPU): the answer runs' shards read as
one and scored against the true authors.

    python starts_choice/scripts/evaluate/run.py --exp evaluate_test_v3.yaml [--tag T]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from starts_choice.evaluate.pipeline import run_evaluate

EXPERIMENT = "starts_choice"


def main(argv=None):
    """``argv``: the command line (None: sys.argv). Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_evaluate(a.exp, tag=a.tag)


if __name__ == "__main__":
    main()
