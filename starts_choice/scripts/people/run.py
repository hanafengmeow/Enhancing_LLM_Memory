"""starts_choice, the people step (starts_choice/src/starts_choice/people/; CPU, no model): per paper the distinct name
spellings of the options of a lists run, one spelling an option of the names question, nothing merged.

    python starts_choice/scripts/people/run.py --exp people_starts_all_v3.yaml [--tag T]

It needs the complete lists run the experiment file names (its options.jsonl.gz here: core's fetch.py brings it from
the backup). The same command on a complete run does nothing.
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from starts_choice.people.pipeline import run_people

EXPERIMENT = "starts_choice"


def main(argv=None):
    """``argv``: the command line (None: sys.argv). Returns the run folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_people(a.exp, tag=a.tag)


if __name__ == "__main__":
    main()
