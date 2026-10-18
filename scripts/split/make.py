"""Split (CPU): choose the papers for steering once and split them into build / tune / test.

    python scripts/split/make.py --name NAME --label-run label/<run id> [--group-column group|group_tight]
                                 [--allow-failed-checks] [--allow-failed-floor-check]   # plan v3: parts and blocks from a label run
    python scripts/split/make.py --name NAME                                            # the v1 way: from base.yaml -> split (a filter run)

Settings: config/base.yaml -> split (for a label run label_bins, group_fractions -- every group's parts and shares,
a group not listed gets none -- and min_test_known; for the filter-run path fractions, the filter run, the citation
bins, the group, n_unknown) and seed. --group-column names the
label column the groups come from: group (the plain rule, default) or group_tight (the tightened rule: plan_v3.md
1.4, when the floor check failed and the other two checks passed); the card records it (group_column).
Writes data/splits/<NAME>/split.csv and card.json (how it was made). An existing split is never
overwritten: a split is frozen once a run has used it, so new settings need a new name. A label run
whose checks failed (run.json -> checks_passed false) is refused unless --allow-failed-checks is given;
one whose floor check refuses the chosen column (checks.floor.exceeded for group, exceeded_tight for
group_tight) unless --allow-failed-floor-check; both flags are recorded in card.json. The known test papers under
each group column are printed and recorded, with a note under split.min_test_known (plan 9b; never a refusal).
"""

from elm import cli
from elm.stages.split import pipeline


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--name", required=True, help="the split's name, e.g. v2: data/splits/<name>/")
    ap.add_argument("--label-run", default=None, help="the label run, by run id (label/<run id>); without it, base.yaml -> split")
    ap.add_argument("--group-column", default=pipeline.GROUP_COLUMN, choices=list(pipeline.GROUP_COLUMNS),
                    help="the label column the groups come from: group (plain rule, default) or group_tight (tightened rule)")
    ap.add_argument("--allow-failed-checks", action="store_true",
                    help="split a label run whose checks failed (known-positive, letter mass); recorded in card.json")
    ap.add_argument("--allow-failed-floor-check", action="store_true",
                    help="split by a group column the floor check refuses (its floor-bin pass rate above the maximum, "
                         "or not checked); recorded in card.json")
    args = ap.parse_args()
    with cli.clean_exit():
        pipeline.make(args.name, label_run=args.label_run, allow_failed_checks=args.allow_failed_checks,
                      group_column=args.group_column, allow_failed_floor_check=args.allow_failed_floor_check)


if __name__ == "__main__":
    main()
