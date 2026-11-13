"""Train one BiPO vector (bipo/docs/designdoc.md, the train step), on a GPU:

    python bipo/scripts/train/run.py --exp train_rewritten.yaml [--layer L] [--limit N] [--tag T] [--accept-code-change REASON]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from bipo.train.pipeline import run_train

EXPERIMENT = "bipo"


def main(argv=None, model=None, tokenizer=None, wandb_module=None) -> None:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``, ``wandb_module``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in bipo/config/experiments/")
    ap.add_argument("--layer", type=int, default=None, help="the decoder layer (default: the experiment file's)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N training pairs (tag <tag>-L<layer>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    run_train(a.exp, layer=a.layer, limit=a.limit, tag=a.tag, accept_code_change=a.accept_code_change,
              model=model, tokenizer=tokenizer, wandb_module=wandb_module)


if __name__ == "__main__":
    main()
