"""Split (CPU): choose the papers for steering from one filter run and split them once.

    python scripts/split/make.py --name NAME

Settings: config/base.yaml -> split (the filter run, the citation bins, the
group, the fractions, n_unknown) and seed. Writes data/splits/<NAME>/split.csv
(one row per paper: paper_id, bin, split) and card.json (how it was made).
An existing split is never overwritten: a split is frozen once a run has used
it, so new settings need a new name.
"""

from elm import cli
from elm.stages.split import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--name", required=True, help="the split's name, e.g. v2: data/splits/<name>/")
    args = ap.parse_args()
    with cli.clean_exit():
        pipeline.make(args.name)


if __name__ == "__main__":
    main()
