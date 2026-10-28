"""gen-select Step 1 from another team's answers: their sampled answers written as a sample run, so Step 2 reads them
(gen_select/src/gen_select/sample/convert.py). CPU only.

    python gen_select/scripts/sample/convert.py --exp sample_convert_minyan_t10.yaml --source-dir <folder of *.jsonl.gz>
"""

from __future__ import annotations

import argparse

from gen_select.sample.convert import convert_sample
from shared_core.common.config import use_experiment

EXPERIMENT = "gen_select"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in gen_select/config/experiments/)")
    ap.add_argument("--source-dir", required=True, help="the folder of the source's *.jsonl.gz files (outside the repo)")
    ap.add_argument("--tag", help="the run's tag instead of the experiment file's")
    args = ap.parse_args()
    use_experiment(EXPERIMENT)
    convert_sample(args.exp, args.source_dir, tag=args.tag)


if __name__ == "__main__":
    main()
