"""gen-select Step 1, combine: several sample runs of one setting written as one run with more answers per paper
(gen_select/src/gen_select/sample/combine.py). CPU only.

    python gen_select/scripts/sample/combine.py --exp sample_combine_<what>.yaml
"""

from __future__ import annotations

import argparse

from gen_select.sample.combine import combine_samples
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in gen_select/config/experiments/)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    combine_samples(args.exp, tag=args.tag)


if __name__ == "__main__":
    main()
