"""starts_choice, the judge step (starts_choice/src/starts_choice/judge/; no GPU, a paid outside model through
OpenRouter): every candidate of the answer runs labelled as author names, names with other words, no names, or broken.

    python starts_choice/scripts/judge/run.py --exp judge_starts_all_v3.yaml [--limit N] [--tag T] [--mode sync|batch]
        [--accept-code-change REASON] [--drop-unconfirmed]

Every answer costs money: run it only when the user asked for this run (experiments.md). The same command continues a
stopped run: it asks only the papers that have no verdict yet, and polls the batches a stopped run left open instead
of submitting them again. The key: $OPENROUTER_API_KEY, or a .env file ($ELM_ENV_FILE, else .env at the repository's
root).
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from starts_choice.judge.pipeline import MODES, run_judge

EXPERIMENT = "starts_choice"


def main(argv=None):
    """``argv``: the command line (None: sys.argv). Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--mode", choices=MODES, default=None, help="how to ask, instead of the experiment file's mode")
    ap.add_argument("--accept-code-change", metavar="REASON", default=None,
                    help="continue a run although code that can change its rows changed since it started; the reason is "
                         "recorded in run.json")
    ap.add_argument("--drop-unconfirmed", action="store_true",
                    help="a batch written to batches.jsonl whose id never came back did not reach the service: ask its papers again")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_judge(a.exp, limit=a.limit, tag=a.tag, mode=a.mode, accept_code_change=a.accept_code_change,
                     drop_unconfirmed=a.drop_unconfirmed)


if __name__ == "__main__":
    main()
