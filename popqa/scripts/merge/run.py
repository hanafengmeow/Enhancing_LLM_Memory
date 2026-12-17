"""popqa, the merge step: the options of every question text from a judge run (popqa/src/popqa/merge/).

    python popqa/scripts/merge/run.py --exp merge_starts_all.yaml
    python popqa/scripts/merge/run.py --exp merge_starts_all.yaml --model llama-3.1-8b   (that model's judge run)
"""

from __future__ import annotations

import argparse

from popqa.merge.pipeline import run_merge
from shared_core.common.config import use_experiment

EXPERIMENT = "popqa"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="an experiment file (path, or its name in popqa/config/experiments/)")
    ap.add_argument("--model", help="a key of core/config/models.yaml in place of the experiment file's model "
                                    "(recorded in run.json as model_override); every other setting the file's")
    args = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_merge(args.exp, model_key=args.model)


if __name__ == "__main__":
    main()
