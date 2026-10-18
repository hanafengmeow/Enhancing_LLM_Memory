"""What the split reads from a label run before it splits, and what it reports about the result (plan v3 1.4 and
9b): a split built on labels the plan says not to use is refused here, never only described in a document.

    check_label_run(...)       the run exists and is complete; its checks passed; the floor check of the chosen group
                               column; the papers file it read is the one the split reads
    few_known_note(...)        the note when a group column leaves fewer known test papers than about 350 (printed, in
                               card.json; never a refusal: the user decides, plan 9b)

Worked example. The label run's floor bin (0-2) passes 14% of its papers under the plain rule and 6% under the
tightened rule, the maximum is 10%: ``--group-column group`` is refused (the plan says: split with group_tight,
both labels reported), ``--group-column group_tight`` is accepted; with 12% under the tightened rule too, both are
refused. ``--allow-failed-floor-check`` splits anyway and card.json records it.
"""

from __future__ import annotations

from pathlib import Path

from ...common.runs import UpstreamError, read_run_card
from ...common.upstream import check_upstream
from ..label.results import GROUP_COLUMN, TIGHT

# The floor check's verdict on each group column (label run.json -> checks.floor): the plain rate for ``group``,
# the tightened rate for ``group_tight``.
FLOOR_FLAG = {GROUP_COLUMN: "exceeded", f"{GROUP_COLUMN}{TIGHT}": "exceeded_tight"}


def _refuse_unless(allowed: bool, msg: str, flag: str, consequence: str) -> None:
    if not allowed:
        print(f"WARNING: {msg}. Stopping ({flag} splits it anyway).")
        raise UpstreamError(msg)
    print(f"WARNING: {msg}; {flag} given: {consequence}")


def floor_problem(floor: dict | None, group_column: str) -> str | None:
    """Why the floor check (``checks.floor`` of a label run) forbids splitting by ``group_column``, or None when it
    allows it: the column's rate is above the maximum (``exceeded`` for group, ``exceeded_tight`` for
    group_tight), or the check could not run (no complete floor paper) or is not recorded (not a pass)."""
    if not floor:
        return "the label run records no floor check (run.json -> checks.floor)"
    flag = floor.get(FLOOR_FLAG[group_column])
    if flag is False:
        return None
    if flag is None:
        return f"the floor check of the label run could not run for {group_column} (no complete paper of bin {floor.get('bin')})"
    rate = floor["pass_rate"] if group_column == GROUP_COLUMN else floor.get("pass_rate_tight")
    advice = ("plan v3 1.4 and 9b: read the known-positive and letter-mass checks, then split with --group-column "
              f"{GROUP_COLUMN}{TIGHT} (the tightened labels)" if group_column == GROUP_COLUMN else
              "even the tightened labels pass too many floor papers: decide with the user (plan v3 9b)")
    return (f"the floor bin {floor.get('bin')} passes {rate:.1%} of its papers under the {group_column} labels, above the "
            f"maximum {floor.get('max_pass_rate'):.0%}: {advice}")


def check_label_run(label_run: str | Path, group_column: str, papers_sha256: str | None, allow_failed_checks: bool = False,
                    allow_failed_floor_check: bool = False) -> tuple[Path, dict | None]:
    """The label run's folder and its floor check (``checks.floor``, copied into card.json), after these checks:
    it exists and is complete (``check_upstream``); its ``checks_passed`` is true (the known-positive and
    letter-mass checks), else refused unless ``allow_failed_checks``; its floor check allows ``group_column``
    (``floor_problem``), else refused unless ``allow_failed_floor_check``; and its ``settings.papers_sha256`` is
    ``papers_sha256``, the papers file whose authors give the blocks here (refused, no override: the labels and
    the blocks would come from two files)."""
    run_dir = check_upstream(label_run, None)
    card = read_run_card(run_dir) or {}
    passed = card.get("checks_passed")
    if passed is not True:
        msg = (f"label run {label_run} did not pass its checks (checks_passed: {passed!r}; see its run.json -> checks)"
               if passed is False else f"label run {label_run} records no checks_passed in its run.json")
        _refuse_unless(allow_failed_checks, msg, "--allow-failed-checks", "the split rests on suspect labels")
    floor = (card.get("checks") or {}).get("floor")
    problem = floor_problem(floor, group_column)
    if problem:
        _refuse_unless(allow_failed_floor_check, f"label run {label_run}: {problem}", "--allow-failed-floor-check",
                       "the split rests on labels the floor check does not support")
    recorded = (card.get("settings") or {}).get("papers_sha256")
    if recorded != papers_sha256:
        raise UpstreamError(f"label run {label_run} read papers_9108.csv with sha256 {recorded!r}, data/prepared/ holds "
                            f"{papers_sha256!r}: its labels and the blocks of this split would come from two papers files")
    return run_dir, floor


def few_known_note(counts: dict[str, int], group_column: str, minimum: int) -> str | None:
    """The note of plan 9b when a group column (``counts``: {column: known test papers}) leaves fewer than ``minimum``
    known test papers: the chosen column first. None when every column reaches it. Printed and recorded; never a
    refusal (user, 2026-10-14): the user decides before the split is used."""
    low = [c for c in sorted(counts, key=lambda c: c != group_column) if counts[c] is not None and counts[c] < minimum]
    if not low:
        return None
    return (f"fewer than {minimum} known test papers under {', '.join(f'{c} ({counts[c]})' for c in low)}: plan v3 9b says to "
            "compute the smallest detectable effect with these counts and to decide with the user before the split is "
            "used (widen to 'recognised by either draw' or accept lower power)")
