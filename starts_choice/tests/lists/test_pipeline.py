"""The lists step end to end on the made-up papers (the ``answered`` fixture: 6 papers, 4 candidates each, 2 shards)
with a fake judge: the two files, the numbers, the run card, and what is refused."""

import json
from pathlib import Path

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.lists import pipeline
from starts_choice.lists.pipeline import load_experiment, run_lists
from starts_choice.lists.results import CANDIDATE_COLUMNS, OPTION_COLUMNS

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def read(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def test_the_run_end_to_end(judged, lists_exp):
    """p1's candidates "Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee": the first two are the same
    people (option 1), then two more options. p4's fourth candidate is empty: the judge says no_names, it is in no
    option. Every paper's options are numbered from 1."""
    judge_run = judged()
    run = run_lists(lists_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_l")
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "candidates.jsonl.gz", "options.jsonl.gz", "run.json"]
    cands, options = read(run, "candidates"), read(run, "options")
    assert len(cands) == 24 and all(list(c) == list(CANDIDATE_COLUMNS) for c in cands)
    assert all(list(o) == list(OPTION_COLUMNS) for o in options)
    p1 = [o for o in options if o["paper_id"] == "p1"]
    assert [(o["option"], o["text"], o["members"], o["shown"]) for o in p1] == [
        (1, "Ann Lee, Bo Park", [0, 1], 0), (2, "Quin Wrong", [2], 2), (3, "Ann Lee", [3], 3)]
    assert [(c["candidate"], c["option"]) for c in cands if c["paper_id"] == "p1"] == [(0, 1), (1, 1), (2, 2), (3, 3)]
    p4 = [c for c in cands if c["paper_id"] == "p4"]
    assert [(c["label"], c["kept"], c["option"]) for c in p4][3] == ("no_names", False, None)
    by_paper = {}
    for o in options:
        by_paper.setdefault(o["paper_id"], []).append(o["option"])
    assert all(numbers == list(range(1, len(numbers) + 1)) for numbers in by_paper.values()) and len(by_paper) == 6
    assert [o["text"] for o in options if o["paper_id"] == "p2"] == ["Max Other", "Eve Stone"]        # three "Eve Stone" are one
    card = read_run_card(run)
    s, w = card["settings"], card["written"]
    assert s["judge_run"] == f"judge/{judge_run.name}" and s["keep"] == ["names", "names_plus_text"] and s["n_papers"] == 6
    assert card["upstream_runs"] == [*s["answer_runs"], s["judge_run"]] and len(s["answer_runs"]) == 2
    assert w == {"papers": 6, "candidates": 24, "kept": 23, "in_an_option": 23, "options": len(options), "papers_with_options": 6}
    assert card["label_counts"] == {"names": 23, "no_names": 1}
    assert card["options_per_paper"]["min"] == min(map(len, by_paper.values())) and card["options_per_paper"]["max"] == 3
    assert card["flag_counts"]["options_without_a_flag"] == len(options) and "gold" not in json.dumps(cands + options)
    assert run_lists(lists_exp()) == run                                                    # complete: nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run_lists(lists_exp("lists_other.yaml", keep=["names"]))


def test_the_judges_labels_decide_what_enters(judged, lists_exp):
    """p1 judged: candidate 0 names, 1 broken, 2 names_plus_text with the name read out, 3 no_names. With both labels
    kept, candidates 0 and 2 enter; with names only, candidate 0 alone."""
    judged(labels_of={"Ann Lee; Bo Park": ["names", "broken", "names_plus_text", "no_names"]},
           names_of={"Ann Lee; Bo Park": {2: ["Quin Wrong"]}})
    run = run_lists(lists_exp())
    p1 = [c for c in read(run, "candidates") if c["paper_id"] == "p1"]
    assert [(c["label"], c["kept"], c["used_text"], c["option"]) for c in p1] == [
        ("names", True, "Ann Lee; Bo Park", 1), ("broken", False, None, None),
        ("names_plus_text", True, "Quin Wrong", 2), ("no_names", False, None, None)]
    only = run_lists(lists_exp("lists_n.yaml", tag="n", keep=["names"]))
    assert [(c["kept"], c["option"]) for c in read(only, "candidates") if c["paper_id"] == "p1"] == [
        (True, 1), (False, None), (False, None), (False, None)]
    assert read_run_card(only)["written"]["kept"] == read_run_card(run)["written"]["kept"] - 1


def test_several_workers_write_the_same_rows(judged, lists_exp):
    judged()
    one, two = run_lists(lists_exp()), run_lists(lists_exp("lists_w.yaml", tag="w", workers=2))
    assert read(one, "options") == read(two, "options") and read(one, "candidates") == read(two, "candidates")


def test_a_judge_run_that_does_not_fit_is_refused(judged, lists_exp, copy_root, monkeypatch):
    with pytest.raises(UpstreamError, match="0 complete runs tagged j"):
        run_lists(lists_exp())
    judged()
    run = next(p for p in (copy_root / "data" / "runs" / "judge").iterdir())
    card = json.loads((run / "run.json").read_text())
    for key, value, why in [("pool", "starts", "its pool is 'starts'"), ("limit", 2, "its limit is 2"),
                            ("answer_runs", ["answer/x"], "its answer_runs is")]:
        changed = json.loads(json.dumps(card))
        changed["settings"][key] = value
        (run / "run.json").write_text(json.dumps(changed))
        with pytest.raises(UpstreamError, match=why):
            run_lists(lists_exp())
    (run / "run.json").write_text(json.dumps(card))
    real = pipeline.load_verdicts
    monkeypatch.setattr(pipeline, "load_verdicts", lambda d: {**real(d), "verdicts": {k: v for k, v in real(d)["verdicts"].items() if k != "p3"}})
    with pytest.raises(UpstreamError, match="5 verdicts for 6 papers; 1 papers have none \\(the first: p3\\)"):
        run_lists(lists_exp())
    monkeypatch.setattr(pipeline, "load_verdicts", lambda d: {**real(d), "verdicts": {
        k: ({**v, "labels": v["labels"][:3]} if k == "p3" else v) for k, v in real(d)["verdicts"].items()}})
    with pytest.raises(UpstreamError, match="paper p3 has 3 labels for 4 candidates"):
        run_lists(lists_exp())


def test_an_option_that_fails_the_checks_stops_the_run(judged, lists_exp, monkeypatch):
    judged()
    real = pipeline.paper_options

    def stray(candidates, labels, names, keep):
        rows, options = real(candidates, labels, names, keep)
        options[0]["text"] += " "
        return rows, options
    monkeypatch.setattr(pipeline, "paper_options", stray)
    with pytest.raises(RunConfigError, match="paper p1: option 1: its text 'Ann Lee, Bo Park ': white space at an end"):
        run_lists(lists_exp())


@pytest.mark.parametrize("change, message", [
    ({"labels": ["names"]}, "unknown keys"), ({"step": "judge"}, "step"), ({"shards": 0}, "shards"), ({"workers": True}, "workers"),
    ({"papers": []}, "papers"), ({"keep": []}, "keep"), ({"keep": ["names", "names"]}, "keep"), ({"keep": ["lists"]}, "keep"),
    ({"judge_tag": ""}, "judge_tag"), ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(lists_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(lists_exp(**change))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(lists_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(lists_exp(drop=("keep",)))
    exp = load_experiment("lists_starts_all_v3.yaml")
    assert (exp["answer_tag"], exp["shards"], exp["judge_tag"], exp["keep"], exp["tag"]) == \
        ("starts-all-v3", 40, "starts-all-v3-sonnet55", ["names", "names_plus_text"], "starts-all-v3")
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]
