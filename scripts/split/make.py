"""Split (CPU): choose the papers for steering once and split them into build / tune / test.

    python scripts/split/make.py --name NAME --label-run label/<run id>     # plan v3: parts and blocks from a label run
    python scripts/split/make.py --name NAME                                 # the v1 way: from base.yaml -> split (a filter run)

Settings: config/base.yaml -> split (fractions, other_fractions; for the filter-run path the filter
run, the citation bins, the group, n_unknown) and seed. Writes data/splits/<NAME>/split.csv and
card.json (how it was made). An existing split is never overwritten: a split is frozen once a run
has used it, so new settings need a new name.
"""

from elm import cli
from elm.stages.split import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--name", required=True, help="the split's name, e.g. v2: data/splits/<name>/")
    ap.add_argument("--label-run", default=None, help="the label run, by run id (label/<run id>); without it, base.yaml -> split")
    args = ap.parse_args()
    with cli.clean_exit():
        pipeline.make(args.name, label_run=args.label_run)


if __name__ == "__main__":
    main()
