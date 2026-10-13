"""Step 0 (prepare; laptop, CPU, no network): build the collaborator_swap MC questions from the
co-authors fetched by scripts/prepare/fetch_collaborators.py.

    .venv/bin/python scripts/prepare/build_collaborator_questions.py

Writes data/prepared/mc_collaborator_swap.jsonl with one question per paper
whose first author is in the cache. Papers not fetched yet are left out, so the
file can be built from a partial fetch and built again later; the filter stage
asks this mode only for the papers in the file and picks up new ones on resume.

Each wrong option is the true author list with ONE name replaced by a real
co-author of the first author (the old team's hardest construction). If the
first author has fewer than 3 usable co-authors, the old team's code falls
back to same_field_swap; the question then has `fell_back: true`.
"""

from elm import cli
from elm.stages.prepare import pipeline


def main() -> None:
    cli.parser(__doc__).parse_args()
    pipeline.build_collaborator_questions()


if __name__ == "__main__":
    main()
