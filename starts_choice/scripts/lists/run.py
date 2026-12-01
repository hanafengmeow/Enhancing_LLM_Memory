"""starts_choice, the lists step (starts_choice/src/starts_choice/lists/; CPU, no model): per paper the candidates the
judge read as author names, grouped into the distinct author lists that are the options of the choice question.

    python starts_choice/scripts/lists/run.py --exp lists_starts_all_v3.yaml [--tag T]

It needs the complete answer runs and the complete judge run the experiment file names (their row files here: core's
fetch.py brings them from the backup). The same command on a complete run does nothing.
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from starts_choice.lists.pipeline import run_lists

EXPERIMENT = "starts_choice"


def main(argv=None):
    """``argv``: the command line (None: sys.argv). Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_lists(a.exp, tag=a.tag)


if __name__ == "__main__":
    main()
