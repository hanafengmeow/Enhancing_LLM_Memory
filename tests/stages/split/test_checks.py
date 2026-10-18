"""What the split reads from a label run before it splits (elm.stages.split.checks): the floor check per group
column (plan v3 1.4 and 9b), the papers file, and the note on few known test papers."""

import pytest

from elm.common.runs import UpstreamError
from elm.stages.split import checks

FLOOR = {"bin": "0-2", "pass_rate": 0.14, "max_pass_rate": 0.1, "exceeded": True, "pass_rate_tight": 0.06,
         "exceeded_tight": False}


def test_the_floor_check_decides_per_group_column():
    """The plan's worked case: 14% of the floor bin passes the plain rule, 6% the tightened one (maximum 10%):
    group is refused (the plan says split with group_tight), group_tight is allowed; with 12% tightened, both are
    refused; a check that could not run, or none recorded, is no pass."""
    assert "passes 14.0% of its papers under the group labels" in checks.floor_problem(FLOOR, "group")
    assert "split with --group-column group_tight" in checks.floor_problem(FLOOR, "group")
    assert checks.floor_problem(FLOOR, "group_tight") is None
    both = {**FLOOR, "pass_rate_tight": 0.12, "exceeded_tight": True}
    assert "12.0%" in checks.floor_problem(both, "group_tight") and "decide with the user" in checks.floor_problem(both, "group_tight")
    assert checks.floor_problem({**FLOOR, "exceeded": False}, "group") is None
    assert "could not run" in checks.floor_problem({**FLOOR, "exceeded": None}, "group")
    assert "records no floor check" in checks.floor_problem(None, "group")
    assert "could not run" in checks.floor_problem({k: v for k, v in FLOOR.items() if k != "exceeded_tight"}, "group_tight")


def test_check_label_run_refuses_unless_allowed(toy_label_run, capsys):
    t = toy_label_run
    sha = t.write_card(t.run)["settings"]["papers_sha256"]
    run_dir, floor = checks.check_label_run(str(t.run), "group", sha)
    assert run_dir == t.run and floor["exceeded"] is False
    t.write_card(t.run, checks={"floor": FLOOR})
    with pytest.raises(UpstreamError, match="under the group labels"):
        checks.check_label_run(str(t.run), "group", sha)
    assert checks.check_label_run(str(t.run), "group", sha, allow_failed_floor_check=True)[1] == FLOOR
    assert "--allow-failed-floor-check given" in capsys.readouterr().out
    assert checks.check_label_run(str(t.run), "group_tight", sha)[1] == FLOOR           # the tightened rate is fine
    with pytest.raises(UpstreamError, match="two papers files"):                         # no override for another papers file
        checks.check_label_run(str(t.run), "group_tight", "0" * 64, allow_failed_checks=True, allow_failed_floor_check=True)


def test_the_note_on_few_known_test_papers():
    assert checks.few_known_note({"group": 412, "group_tight": 380}, "group", 350) is None
    note = checks.few_known_note({"group": 412, "group_tight": 301}, "group", 350)
    assert note.startswith("fewer than 350 known test papers under group_tight (301)") and "plan v3 9b" in note
    assert checks.few_known_note({"group": 300, "group_tight": 200}, "group_tight", 350).startswith(
        "fewer than 350 known test papers under group_tight (200), group (300)")              # the chosen column first
