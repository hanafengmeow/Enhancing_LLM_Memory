"""The lists step end to end on the made-up papers (the ``answered`` fixture: 6 papers, 4 candidates each, 2 shards)
with a fake judge: the three files, the numbers, the run card, and what is refused."""

import json
from pathlib import Path

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.lists import pipeline
from starts_choice.lists.pipeline import load_experiment, run_lists
from starts_choice.lists.results import CANDIDATE_COLUMNS, FLAG_MEANING, FLAGGED_COLUMNS, OPTION_COLUMNS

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
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "candidates.jsonl.gz", "flagged.jsonl.gz", "options.jsonl.gz", "run.json"]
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
    assert w == {"papers": 6, "candidates": 24, "kept": 23, "in_an_option": 23, "options": len(options),
                 "options_with_repeats_removed": 0, "flagged_lists": 0, "papers_with_options": 6}
    assert card["label_counts"] == {"names": 23, "no_names": 1} and card["out_counts"] == {"in_an_option": 23, "label": 1}
    assert read(run, "flagged") == [] and s["exclude_flags"] == []
    assert card["options_per_paper"]["min"] == min(map(len, by_paper.values())) and card["options_per_paper"]["max"] == 3
    assert card["flag_counts"]["lists_without_a_flag"] == len(options) and "gold" not in json.dumps(cands + options)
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


def test_flagged_lists_stay_out_of_the_options_and_are_written_apart(judged, lists_exp):
    """The user, 2026-12-01: "带标记的先不进数据集". p1's third candidate is read as the one-word name "Wrong": with
    that flag excluded its list is written to flagged.jsonl, p1's options are numbered 1, 2 over the rest, and the
    candidate says why it is in none. Without the exclusion it is option 2 and carries the flag."""
    judged(labels_of={"Ann Lee; Bo Park": ["names", "names", "names_plus_text", "names"]}, names_of={"Ann Lee; Bo Park": {2: ["Wrong"]}})
    run = run_lists(lists_exp(exclude_flags=["one_token_name", "digit"]))
    p1 = [o for o in read(run, "options") if o["paper_id"] == "p1"]
    assert [(o["option"], o["text"]) for o in p1] == [(1, "Ann Lee, Bo Park"), (2, "Ann Lee")]
    flagged = read(run, "flagged")
    assert [(f["paper_id"], f["text"], f["members"], f["flags"]) for f in flagged] == [("p1", "Wrong", [2], ["one_token_name"])]
    assert list(flagged[0]) == list(FLAGGED_COLUMNS)
    assert [(c["option"], c["out"]) for c in read(run, "candidates") if c["paper_id"] == "p1"] == [(1, None), (1, None), (None, "flagged"), (2, None)]
    card = read_run_card(run)
    assert card["settings"]["exclude_flags"] == ["one_token_name", "digit"] and card["written"]["flagged_lists"] == 1
    assert "kept once" in card["settings"]["repeat_rule"] and card["written"]["options_with_repeats_removed"] == 0
    assert "names_plus_text enters with every name the judge read" in card["settings"]["cut_rule"]
    assert card["out_counts"] == {"flagged": 1, "in_an_option": 22, "label": 1} and card["flag_counts"]["one_token_name"] == 1
    plain = run_lists(lists_exp("lists_p.yaml", tag="p"))
    assert [(o["option"], o["text"], o["flags"]) for o in read(plain, "options") if o["paper_id"] == "p1"] == [
        (1, "Ann Lee, Bo Park", []), (2, "Wrong", ["one_token_name"]), (3, "Ann Lee", [])]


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

    def stray(candidates, labels, names, keep, exclude):
        rows, options, flagged = real(candidates, labels, names, keep, exclude)
        options[0]["text"] += " "
        return rows, options, flagged
    monkeypatch.setattr(pipeline, "paper_options", stray)
    with pytest.raises(RunConfigError, match="paper p1: option 1: its text 'Ann Lee, Bo Park ': white space at an end"):
        run_lists(lists_exp())


@pytest.mark.parametrize("change, message", [
    ({"labels": ["names"]}, "unknown keys"), ({"step": "judge"}, "step"), ({"shards": 0}, "shards"), ({"workers": True}, "workers"),
    ({"papers": []}, "papers"), ({"keep": []}, "keep"), ({"keep": ["names", "names"]}, "keep"), ({"keep": ["lists"]}, "keep"),
    ({"keep": ["names", "no_names"]}, "keep must be a list of different labels of \\('names', 'names_plus_text'\\)"),   # no rule to enter with
    ({"keep": ["broken"]}, "keep"), ({"exclude_flags": {"digit": True}}, "exclude_flags"), ({"exclude_flags": ""}, "exclude_flags"),
    ({"exclude_flags": None}, "exclude_flags"),
    ({"judge_tag": ""}, "judge_tag"), ({"model": "gpt"}, "unknown model"), ({"exclude_flags": ["names"]}, "exclude_flags"),
    ({"exclude_flags": ["digit", "digit"]}, "exclude_flags"), ({"exclude_flags": "digit"}, "exclude_flags"),
    ({"first_candidates": 0}, "first_candidates"), ({"first_candidates": "8"}, "first_candidates"),
    ({"first_candidates": True}, "first_candidates"), ({"first_candidates": None}, "first_candidates")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(lists_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(lists_exp(**change))


def test_only_the_first_candidates_of_a_paper_enter(judged, lists_exp):
    """The user, 2026-12-01: "再做一轮 8 个 head 的": the options from the first N starts only. p1's candidates "Ann Lee;
    Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee": with the first 2 read, one option (the first two are the same
    people) and two candidate rows; with the first 3, two options. More than a paper's candidates is refused."""
    judged()
    two = run_lists(lists_exp("lists_2.yaml", tag="f2", first_candidates=2))
    assert [(o["option"], o["text"], o["members"]) for o in read(two, "options") if o["paper_id"] == "p1"] == [(1, "Ann Lee, Bo Park", [0, 1])]
    assert [(c["candidate"], c["option"]) for c in read(two, "candidates") if c["paper_id"] == "p1"] == [(0, 1), (1, 1)]
    card = read_run_card(two)
    assert card["settings"]["first_candidates"] == 2 and card["written"]["candidates"] == 12
    assert "the first 2 of the pool" in (two / "README.md").read_text()
    three = run_lists(lists_exp("lists_3.yaml", tag="f3", first_candidates=3))
    assert [o["text"] for o in read(three, "options") if o["paper_id"] == "p1"] == ["Ann Lee, Bo Park", "Quin Wrong"]
    with pytest.raises(RunConfigError, match="first_candidates is 5, 6 paper\\(s\\) have fewer candidates \\(the first: p1, 4\\)"):
        run_lists(lists_exp("lists_5.yaml", tag="f5", first_candidates=5))


def test_a_run_written_before_first_candidates_read_every_candidate(judged, lists_exp):
    """lists/2026-12-01_qwen3-32b_starts-all-v3 was written before the key existed: its card is read as
    first_candidates "all", so the same command finds it complete; any other number is other settings."""
    judged()
    run = run_lists(lists_exp())
    card = json.loads((run / "run.json").read_text())
    del card["settings"]["first_candidates"]
    (run / "run.json").write_text(json.dumps(card))
    assert run_lists(lists_exp()) == run                                                    # complete: nothing to do
    with pytest.raises(RunConfigError, match="other settings \\(first_candidates\\)"):
        run_lists(lists_exp(first_candidates=4))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(lists_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(lists_exp(drop=("keep",)))
    exp = load_experiment("lists_starts_all_v3.yaml")
    assert (exp["answer_tag"], exp["shards"], exp["judge_tag"], exp["keep"], exp["tag"]) == \
        ("starts-all-v3", 40, "starts-all-v3-sonnet55", ["names", "names_plus_text"], "starts-all-v3")
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]
    assert exp["exclude_flags"] == list(FLAG_MEANING)                    # every flag: the user, 2026-12-01
    assert exp["first_candidates"] == "all"
    eight = load_experiment("lists_starts_first8_v3.yaml")
    assert (eight["first_candidates"], eight["tag"]) == (8, "starts-first8-v3")
    assert {k: v for k, v in eight.items() if k not in ("description", "tag", "first_candidates", "file")} == \
        {k: v for k, v in exp.items() if k not in ("description", "tag", "first_candidates", "file")}
