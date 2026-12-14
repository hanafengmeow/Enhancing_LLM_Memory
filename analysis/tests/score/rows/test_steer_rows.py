"""steer_rows.py: the section's shared values are checked; the pushed and the unpushed setting are picked out of an
answers file and the controls dropped; a missing setting, a duplicate row, a row without a column, papers other than
the table's test papers, an answer that is no text and rows scored against another author list are refused; an empty
answer is an answer."""

import json

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from steer_runs import BASELINE, BIPO_SETTING, PUSHED, TABLE, TEST_IDS, answers, rows

from analysis.score.rows import steer_rows

SPEC = {"setting": BIPO_SETTING, "baseline_setting": "baseline", "paper_table": TABLE}
PAPER_COLUMNS = ("group", "block_id", "citation_bin")


def _rows(**change):
    return rows(answers(BIPO_SETTING, **change), "setting", "text", paper_columns=True)


def _load(mine, spec=SPEC, paper_columns=PAPER_COLUMNS):
    return steer_rows.load_steer_rows(spec, mine, "setting", "text", paper_columns, "tune/r")


@pytest.mark.parametrize("change", [
    {"setting": ""}, {"setting": None}, {"baseline_setting": " "}, {"baseline_setting": 3}, {"setting": "baseline"},
    {"paper_table": None}, {"paper_table": "starts_choice"}, {"paper_table": {"folder": "starts_choice"}},
    {"paper_table": {**TABLE, "part": "test"}}, {"paper_table": {**TABLE, "folder": "analysis"}},
    {"paper_table": {**TABLE, "folder": "nowhere"}}, {"paper_table": {**TABLE, "inputs": []}}])
def test_a_section_with_a_wrong_value_is_refused(change):
    steer_rows.check_section(SPEC, "x.yaml")
    assert steer_rows.KEYS == ("setting", "baseline_setting", "paper_table") and steer_rows.PART == "test"
    with pytest.raises(ConfigError):
        steer_rows.check_section({**SPEC, **change}, "x.yaml")


def test_the_two_settings_are_picked_and_the_controls_dropped():
    """Worked example (the module's): 3 settings x 3 papers; the pushed and the unpushed setting are kept, each row cut
    down to the columns named; the control's rows are dropped as the stream passes."""
    got = steer_rows.pick_settings(iter(_rows()), (BIPO_SETTING, "baseline"), "setting", ("text", "finish_reason"), "tune/r")
    assert list(got) == [BIPO_SETTING, "baseline"] and all(list(by_paper) == TEST_IDS for by_paper in got.values())
    assert got[BIPO_SETTING]["p3"] == {"text": "Flo Ward; Gus Hill", "finish_reason": "stop"}
    assert got["baseline"]["p5"] == {"text": "Ivy Chen; Jo Ki", "finish_reason": "length"}


def test_a_missing_setting_a_duplicate_row_and_a_row_without_a_column_are_refused():
    mine, wanted, columns = _rows(), (BIPO_SETTING, "baseline"), ("text", "finish_reason", "m", "u")
    with pytest.raises(UpstreamError, match="tune/r: no row under the setting\\(s\\) \\['bipo-ep20-m2'\\]; the file's settings are "
                                            "\\['baseline', 'bipo-ep20-m1', 'random-s1'\\]"):
        steer_rows.pick_settings(mine, ("bipo-ep20-m2", "baseline"), "setting", columns, "tune/r")
    with pytest.raises(UpstreamError, match="no row under the setting\\(s\\) \\['bipo-ep20-m1', 'baseline'\\]; the file's settings are \\[\\]"):
        steer_rows.pick_settings([], wanted, "setting", columns, "tune/r")                          # an empty file
    with pytest.raises(UpstreamError, match="paper p4 has two rows under the setting baseline"):
        steer_rows.pick_settings([*mine, mine[1]], wanted, "setting", columns, "tune/r")
    steer_rows.pick_settings([*mine, mine[-1]], wanted, "setting", columns, "tune/r")              # a control twice: not read
    with pytest.raises(UpstreamError, match="row 2 \\(paper p4, setting baseline\\) lacks \\['u'\\]"):
        steer_rows.pick_settings([{k: v for k, v in r.items() if (k, r["paper_id"]) != ("u", "p4")} for r in mine], wanted, "setting", columns, "tune/r")
    with pytest.raises(UpstreamError, match="row 1 lacks \\['setting'\\]"):
        steer_rows.pick_settings([{"setting_id": "baseline", "paper_id": "p3"}], wanted, "setting", columns, "tune/r")
    with pytest.raises(UpstreamError, match="row 1 lacks \\['paper_id'\\]"):
        steer_rows.pick_settings([{"setting": "baseline"}], wanted, "setting", columns, "tune/r")


def test_the_rows_of_a_run_are_read_against_the_table_s_test_papers(starts):
    """The six papers of the table; the run answered its three test papers (p3, p4, p5). The method's answer of a paper
    is its text under the pushed setting, the baseline's its text under the unpushed one; p5's pushed answer is empty:
    an answer without names, never a refusal."""
    got = _load(iter(_rows()))
    assert got["read_ids"] == TEST_IDS and [p["paper_id"] for p in got["papers"]] == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert got["method"] == PUSHED and got["baseline"] == BASELINE and got["method"]["p5"] == ("", "stop")
    assert list(got["method"]) == TEST_IDS and got["papers_sha256"] == starts.sha
    assert got["inputs"][0]["file"] == "starts_choice/data/inputs/papers_all.jsonl"
    caa = steer_rows.load_steer_rows(SPEC, rows(answers(BIPO_SETTING), "setting_id", "generated_text", False)[::-1],
                                     "setting_id", "generated_text", (), "copy")
    assert caa["method"] == PUSHED and list(caa["baseline"]) == TEST_IDS                            # the table's order, whatever the file's


def test_papers_other_than_the_table_s_test_papers_are_refused(starts):
    mine = _rows()
    with pytest.raises(UpstreamError, match="tune/r, setting bipo-ep20-m1: 1 of the 3 test papers of the paper table have no row \\(the first: p4\\)"):
        _load([r for r in mine if (r["setting"], r["paper_id"]) != (BIPO_SETTING, "p4")])
    with pytest.raises(UpstreamError, match="setting baseline: 2 of the 3 test papers of the paper table have no row \\(the first: p3\\)"):
        _load([r for r in mine if r["setting"] != "baseline" or r["paper_id"] == "p5"])
    tune = {**mine[0], "paper_id": "p1"}                                                            # p1 is a tune paper of the table
    with pytest.raises(UpstreamError, match="setting baseline: 1 paper\\(s\\) are no test papers of the paper table \\(the first: p1\\)"):
        _load([*mine, tune])
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) are no test papers of the paper table \\(the first: p9\\)"):
        _load([*mine, {**mine[0], "paper_id": "p9"}])
    lines = (starts.inputs / "papers_all.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (starts.inputs / "papers_tune.jsonl").write_text("".join(l for l in lines if json.loads(l)["part"] == "tune"), encoding="utf-8")
    with pytest.raises(UpstreamError, match="the paper table \\['papers_tune.jsonl'\\] holds no paper of the test part"):
        _load(mine, {**SPEC, "paper_table": {**TABLE, "inputs": ["papers_tune.jsonl"]}})
    with pytest.raises(ConfigError, match="input files missing"):
        _load(mine, {**SPEC, "paper_table": {**TABLE, "inputs": ["nowhere.jsonl"]}})


def _changed(paper, setting="baseline", **change):
    return [{**r, **change} if (r["setting"], r["paper_id"]) == (setting, paper) else r for r in _rows()]


def test_rows_that_do_not_fit_the_table_are_refused(starts):
    """p3 has two true authors (Flo Ward, Gus Hill) in the table: a row that stores m + u = 3 was scored against
    another author list. A row's group, author block and citation bin are the table's (BiPO's rows repeat them)."""
    with pytest.raises(UpstreamError, match="setting baseline: 1 row\\(s\\) were scored against another author list than the paper "
                                            "table's.*the first: paper p3: m 1, u 2, the table has 2"):
        _load(_changed("p3", m=1, u=2))
    _load(_changed("p3", m=1, u=1))                                                                 # another split of the same sum fits
    for stored in ({"m": None}, {"u": float("nan")}, {"m": 0.0, "u": 2.0}, {"m": True, "u": 1}):   # no value, NaN, not counts
        with pytest.raises(UpstreamError, match="were scored against another author list"):
            _load(_changed("p3", **stored))
    with pytest.raises(UpstreamError, match="setting bipo-ep20-m1: 1 row\\(s\\) give their paper another group / block_id / citation_bin "
                                            "than the paper table \\(the first: paper p5: \\['known', 5, '4097\\+'\\], the table has "
                                            "\\['recalled', 5, '4097\\+'\\]\\)"):
        _load(_changed("p5", BIPO_SETTING, group="known"))
    for change in ({"block_id": 9}, {"citation_bin": "0-2"}):
        with pytest.raises(UpstreamError, match="give their paper another"):
            _load(_changed("p5", **change))
    _load(_changed("p5", group="known"), paper_columns=())                                          # a file without paper columns: not compared
    for change in ({"text": None}, {"finish_reason": None}, {"finish_reason": ""}, {"text": ["Flo Ward"]}):
        with pytest.raises(UpstreamError, match="1 row\\(s\\) have an answer or a finish reason that is no text \\(the first: paper p4\\)"):
            _load(_changed("p4", **change))
