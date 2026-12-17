"""sources/recognition_select.py: a select run of the papers' recognition (starts_choice.select) read as a method's
answer, one answer a paper (the selected spellings in option order, joined by the people run's separator), checked
against its selection position by position; a select run of another model, pool or input files is refused; the flags
of a true list. The scores built on it (retained, recovered, lost) are tested in tests/score/test_pipeline_transitions.py."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import PAPERS

from analysis.score.answers import NO_READER, Answer
from analysis.score.sources import SOURCES, final_answer_rule, has_own_baseline, only_part, recognition_select

from ..conftest import POOL, REF, SELECT_SPEC, SELECTED, pool, predictions

SPEC = SELECT_SPEC


def test_the_kind_is_registered_with_its_keys_and_no_reader():
    assert SOURCES["recognition_select"] is recognition_select and recognition_select.KIND == "recognition_select"
    assert not has_own_baseline("recognition_select") and only_part("recognition_select") is None
    assert recognition_select.KEYS == ("folder", "inputs", "select_run", "pools")
    assert recognition_select.FINAL_ANSWER == NO_READER == final_answer_rule("recognition_select")
    assert recognition_select.TRANSITIONS is True                          # the one kind with the extra output
    assert [k for k, m in SOURCES.items() if getattr(m, "TRANSITIONS", False)] == ["recognition_select"]
    recognition_select.check_section(SPEC, "x.yaml")
    recognition_select.check_section({**SPEC, "select_run": None}, "x.yaml")      # the one file: named on the command line
    for change in ({"select_run": ""}, {"select_run": "people/x"}, {"select_run": "select/"}, {"select_run": 3},
                   {"pools": {}}, {"pools": {"qwen3-32b": POOL}}, {"pools": {"qwen3-32b": []}}, {"pools": {"no-such-model": [POOL]}},
                   {"pools": {"qwen3-32b": ["merge/x"]}}, {"pools": {"qwen3-32b": [POOL, POOL]}}, {"inputs": []}, {"folder": "analysis"}):
        with pytest.raises(ConfigError):
            recognition_select.check_section({**SPEC, **change}, "x.yaml")


def test_the_run_tag_holds_the_select_run_s_own_tag():
    assert recognition_select.run_tag(SPEC, "qwen3-32b", "recognition-v1") == "recognition-v1-binary-k8-v1"
    # The select run's folder holds the model's slug (shared_core.common.runs.model_slug), not its key: a key whose slug
    # differs still finds it ("Org/Qwen3_32B" -> "qwen3-32b").
    assert recognition_select.run_tag(SPEC, "Org/Qwen3_32B", "recognition-v1") == "recognition-v1-binary-k8-v1"
    for spec, model in (({**SPEC, "select_run": None}, "qwen3-32b"), (SPEC, "qwen2.5-72b")):
        with pytest.raises(ConfigError):
            recognition_select.run_tag(spec, model, "recognition-v1")


def test_one_answer_a_paper_its_selected_spellings_in_option_order(starts, select):
    calls = select()
    ref = pool(starts)
    got = recognition_select.load(SPEC, "qwen3-32b")
    assert calls == [REF]
    assert got["answers"] == {"p1": [Answer("Ann Lee; Bo Park")], "p2": [Answer("")], "p3": [Answer("Gus Hill")],
                              "p4": [Answer("Hal Young")], "p5": [Answer("Ivy Chen; Zed Nobody")], "p6": [Answer("Kay Moss")]}
    ids = [p[0] for p in PAPERS]
    assert got["orders"] == dict.fromkeys(ids, 1) and got["read_ids"] == ids and [p["paper_id"] for p in got["papers"]] == ids
    assert got["kind"] == "recognition_select" and got["folder"] == "starts_choice" and got["readers"] == {} and got["partial"] is None
    assert got["upstream_runs"] == [REF, ref] and got["papers_sha256"] == starts.sha
    assert got["settings"]["select_run"] == REF and got["settings"]["pool_run"] == ref and got["settings"]["changed_texts"] == []
    assert got["answer_runs"] is None                                       # the lists run of the fixture names none


def test_a_select_run_on_disk_is_read_through_starts_choice_s_loader(starts):
    """No replacement: a select run written as the select step writes it (predictions.jsonl, PREDICTION_COLUMNS) is read
    by starts_choice.select.results.load_predictions and gives the same answers."""
    from starts_choice.select.results import PREDICTION_COLUMNS, PREDICTIONS_FILE
    ref = pool(starts)
    rows = [{"paper_id": pid, **row} for pid, row in predictions().items()]
    assert all(list(r) == list(PREDICTION_COLUMNS) for r in rows)
    starts._run(starts.folder, "select", REF.split("/", 1)[1], {"settings": {"model": "qwen3-32b", "pool_run": ref, "papers_sha256": starts.sha},
                                                                "written": {"papers": len(rows)}}, {PREDICTIONS_FILE: rows})
    got = recognition_select.load(SPEC, "qwen3-32b")
    assert got["answers"]["p1"] == [Answer("Ann Lee; Bo Park")] and got["answers"]["p2"] == [Answer("")]
    assert got["upstream_runs"] == [REF, ref]


def test_a_name_read_with_another_text_is_recorded_not_refused(starts, select):
    """The regression case of design 7.3: a final apostrophe on the last name is removed by the reader; and a
    "surname, first name" spelling is read in the other order. The count still matches: recorded, never refused."""
    pool(starts)
    select(predictions({**SELECTED, "p1": [(2, "Ann Lee"), (7, "Daniel Král'")], "p6": [(4, "Moss, Kay")]}))
    got = recognition_select.load(SPEC, "qwen3-32b")
    assert got["settings"]["changed_texts"] == [
        {"paper_id": "p1", "candidate": 7, "raw": "Daniel Král'", "read": "Daniel Král"},
        {"paper_id": "p6", "candidate": 4, "raw": "Moss, Kay", "read": "Kay Moss"}]


@pytest.mark.parametrize("picks, candidate", [
    ([(2, "Ann Lee"), (3, "none")], 3),                      # dropped: the item "none" is no name
    ([(2, "Ann Lee"), (5, "Ann Lee.")], 5),                  # merged: the same name once
    ([(4, "Ann Lee and Bo Park")], 4)])                      # split: two names read from one spelling
def test_a_name_dropped_merged_or_split_refuses_the_run_naming_paper_and_candidate(starts, select, picks, candidate):
    pool(starts)
    select(predictions({**SELECTED, "p1": picks}))
    with pytest.raises(UpstreamError, match=f"p1.*candidate {candidate}"):
        recognition_select.load(SPEC, "qwen3-32b")


@pytest.mark.parametrize("change, message", [
    ({"p6": {"text": "Lou Reed"}}, "p6"),                                     # the text is not its spellings joined
    ({"p1": {"selected": [5, 2], "names": ["Bo Park", "Ann Lee"], "text": "Bo Park; Ann Lee"}}, "p1"),   # not in option order
    ({"p1": {"selected": [2, 2], "names": ["Ann Lee", "Ann Lee"], "text": "Ann Lee; Ann Lee"}}, "p1"),   # a candidate twice
    ({"p1": {"names": ["Ann Lee"]}}, "p1"),                                   # ids and spellings of other lengths
    ({"p3": {"part": "tune"}}, "p3"),                                          # another part than the paper table's
    ({"p4": {"block_id": 99}}, "p4")])                                         # another author block
def test_a_prediction_that_does_not_fit_its_paper_is_refused(starts, select, change, message):
    pool(starts)
    select(predictions(**change))
    with pytest.raises(UpstreamError, match=message):
        recognition_select.load(SPEC, "qwen3-32b")


def test_a_select_run_of_another_model_pool_or_input_files_or_papers_is_refused(starts, select):
    pool(starts)
    for kwargs, message in (({"model": "qwen2.5-72b"}, "qwen2.5-72b"), ({"pool_run": "people/2026-12-09_qwen3-32b_other"}, "pool"),
                            ({"sha": ["0" * 64]}, "sha256"), ({"status": "started"}, "not a complete run")):
        select(**kwargs)
        with pytest.raises(UpstreamError, match=message):
            recognition_select.load(SPEC, "qwen3-32b")
    select(pool_run=POOL)
    with pytest.raises(UpstreamError, match="pool"):                         # its pool is not among the section's for the model
        recognition_select.load({**SPEC, "pools": {"qwen3-32b": ["people/2026-12-09_qwen3-32b_other"]}}, "qwen3-32b")
    with pytest.raises(ConfigError, match="no pool of qwen3-14b"):
        recognition_select.load(SPEC, "qwen3-14b")
    with pytest.raises(ConfigError, match="--select-run"):
        recognition_select.load({**SPEC, "select_run": None}, "qwen3-32b")
    preds = predictions()
    select({k: v for k, v in preds.items() if k != "p6"})                    # a paper of the table without a prediction
    with pytest.raises(UpstreamError, match="p6"):
        recognition_select.load(SPEC, "qwen3-32b")
    select({**preds, "p9": preds["p6"]})                                      # a prediction for a paper not in the table
    with pytest.raises(UpstreamError, match="p9"):
        recognition_select.load(SPEC, "qwen3-32b")
    select()
    with pytest.raises(UpstreamError):                                        # another select run than the one named
        recognition_select.load({**SPEC, "select_run": "select/2026-12-17_qwen3-32b_binary-k16-v1"}, "qwen3-32b")


def test_flags_of_a_gold_list():
    assert recognition_select.gold_flags(["Ann Lee", "Bo Park"]) == {"gold_repeated": False, "gold_same_initial": False}
    assert recognition_select.gold_flags(["Ann Lee", "Bo Park", "Ann Lee"]) == {"gold_repeated": True, "gold_same_initial": False}
    assert recognition_select.gold_flags(["Flo Ward", "Fay Ward"]) == {"gold_repeated": False, "gold_same_initial": True}
    assert recognition_select.gold_flags(["Flo Ward", "F. Ward", "Flo Ward"]) == {"gold_repeated": True, "gold_same_initial": True}
