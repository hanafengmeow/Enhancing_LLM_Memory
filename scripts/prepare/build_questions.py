"""Step 0 (prepare; laptop, CPU): choose the candidate papers and build their multiple-choice questions.

    .venv/bin/python scripts/prepare/build_questions.py

With `prepare.per_bin: all` in config/base.yaml this is every one of the 9,108
papers (13 citation bins); with a number it is a random sample per bin.
Writes data/prepared/papers_9108.csv and data/prepared/mc_<mode>.jsonl for
random_field, same_field_swap and no_title, and prints a short report. Needs
the old team's repo (base.yaml -> paths.old_repo), imported read-only.
"""

from elm import cli
from elm.stages.prepare import pipeline


def main() -> None:
    cli.parser(__doc__).parse_args()
    pipeline.build_questions()


if __name__ == "__main__":
    main()
