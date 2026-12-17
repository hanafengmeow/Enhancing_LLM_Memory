"""starts_choice, the select step (starts_choice/src/starts_choice/select/; CPU): the spellings of a pool whose
recognition score is at least a tau fitted on the tune part only, per paper, as the answer text.

    python starts_choice/scripts/select/run.py --exp select_v1.yaml --scores recognize/<run id> --shards N [--tag T]
    python starts_choice/scripts/select/run.py --exp select_v1.yaml --frequency people/<run id> [--tag T]

--scores: a recognize run without its shard suffix (its rows: core's fetch.py); --frequency: the same-pool frequency
control from a people run. The same command on a complete run does nothing.
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from starts_choice.select.pipeline import run_select

EXPERIMENT = "starts_choice"


def main(argv=None):
    """``argv``: the command line (None: sys.argv). Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores", help="a recognize run reference, without the shard suffix")
    source.add_argument("--frequency", help="a people run reference: the same-pool frequency control")
    ap.add_argument("--shards", type=int, default=None, help="the recognize run's shards (with --scores)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_select(a.exp, scores=a.scores, shards=a.shards, frequency=a.frequency, tag=a.tag)


if __name__ == "__main__":
    main()
