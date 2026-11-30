"""The answer step end to end on the tiny random model: the rows it writes for each pool, the run card, the shards, the
experiment file's checks, and the two experiment files of the design."""

import json
from collections import Counter
from pathlib import Path

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, is_finished, read_run_card

from starts_choice.answer import pipeline
from starts_choice.answer.pipeline import load_experiment, run_answer
from starts_choice.answer.results import CANDIDATE_COLUMNS, LIST_COLUMNS, QUESTION_COLUMNS

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def _rows(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def test_the_two_experiment_files_hold_the_design():
    """config/experiments/: the starts pool on all 9,108 papers and the comparator on the test papers, the same
    candidates, menus, prompt, orders and seed (designdoc.md, the setting)."""
    starts, ordinary = load_experiment("answer_starts_all_v3.yaml"), load_experiment("answer_ordinary_test_v3.yaml")
    assert (starts["pool"], starts["tag"], starts["papers"]) == \
        ("starts", "starts-all-v3", ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"])
    assert (ordinary["pool"], ordinary["tag"], ordinary["papers"]) == ("ordinary", "ordinary-test-v3", ["papers_test_v3.jsonl"])
    for exp in (starts, ordinary):
        assert (exp["model"], exp["n_candidates"], exp["max_new_tokens"], exp["menus"]) == ("qwen3-32b", 32, 96, [8, 32])
        assert (exp["prompt"], exp["n_orders"], exp["answer_max_new_tokens"], exp["seed"]) == ("mc_choose_lists_v2.txt", 4, 16, 42)
        assert (exp["batch_size"], exp["question_batch_size"]) == (32, 16)


def test_the_three_input_files_hold_every_paper_of_the_dataset_once():
    """data/inputs/: 3,446 build + 1,833 tune + 3,829 test papers = the 9,108 papers, none twice; only the test file
    holds stored samples (32 a paper), so the comparator pool runs on it alone."""
    ids, parts, samples = Counter(), Counter(), Counter()
    for name in load_experiment("answer_starts_all_v3.yaml")["papers"]:
        for line in open(FOLDER / "data" / "inputs" / name, encoding="utf-8"):
            p = json.loads(line)
            ids[p["paper_id"]] += 1
            parts[p["part"]] += 1
            samples[(p["part"], len(p["ordinary_samples"]))] += 1
    assert len(ids) == sum(ids.values()) == 9108 and dict(parts) == {"build": 3446, "tune": 1833, "test": 3829}
    assert dict(samples) == {("build", 0): 3446, ("tune", 0): 1833, ("test", 32): 3829}


@pytest.mark.parametrize("change, message", [
    ({"menuz": [2]}, "unknown keys"), ({"step": "evaluate"}, "step"), ({"pool": "cues"}, "pool"),
    ({"n_candidates": 0}, "n_candidates"), ({"max_new_tokens": 1}, "at least 2"), ({"batch_size": True}, "batch_size"), ({"question_batch_size": 0}, "question_batch_size"),
    ({"seed": "x"}, "seed"), ({"seed": -1}, "seed"), ({"menus": [2, 8]}, "menus"), ({"menus": [2, 2]}, "menus"),
    ({"menus": []}, "menus"), ({"n_orders": 0}, "n_orders"), ({"papers": "papers_tune.jsonl"}, "papers"),
    ({"papers": []}, "papers"), ({"prompt": "no_such_prompt.txt"}, "no prompt file"), ({"prompt": ""}, "prompt"),
    ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(answer_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(answer_exp(**change))


def test_a_missing_key_is_refused(answer_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(answer_exp(drop=("seed",)))


def test_the_ordinary_pool_end_to_end_with_the_hand_computed_lists(inputs, answer_exp, tokenizer, tiny_model):
    """The six papers of conftest.PAPERS, 4 stored samples each, menus 2 and 4, 2 orders. p1's samples are "Ann Lee; Bo
    Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee": the first two are one list, so its menu of 2 holds one list (no
    question) and its menu of 4 holds three."""
    run = run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)
    assert is_finished(run) and run.name.endswith("_qwen3-32b_t") and (run / "README.md").exists()
    cands, lists, questions = _rows(run, "candidates"), _rows(run, "lists"), _rows(run, "questions")
    assert len(cands) == 6 * 4 and all(list(c) == list(CANDIDATE_COLUMNS) for c in cands)
    assert all(c["pool"] == "ordinary" and c["sample_index"] == c["candidate"] and c["start"] is None and c["token_ids"] is None
               and c["overhead_tokens"] == 0 and c["prompt_tokens"] > 0 for c in cands)
    assert [c["text"] for c in cands if c["paper_id"] == "p1"] == ["Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee"]
    assert all(c["forward_sum"] == pytest.approx(sum(c["token_logps"])) and len(c["token_logps"]) >= 1 for c in cands)
    assert all(list(r) == list(LIST_COLUMNS) for r in lists)
    by_menu = {}
    for r in lists:
        by_menu.setdefault((r["paper_id"], r["k"]), []).append(r)
    assert {key: len(v) for key, v in by_menu.items()} == {
        ("p1", 2): 1, ("p1", 4): 3, ("p2", 2): 2, ("p2", 4): 2, ("p3", 2): 1, ("p3", 4): 3,
        ("p4", 2): 2, ("p4", 4): 3, ("p5", 2): 2, ("p5", 4): 3, ("p6", 2): 2, ("p6", 4): 3}       # p4's 4th sample is empty
    assert [(r["list_id"], r["members"], r["shown"], r["shown_text"], r["option"]) for r in by_menu[("p1", 4)]] == [
        (0, [0, 1], 0, "Ann Lee; Bo Park", "Ann Lee, Bo Park"), (1, [2], 2, "Quin Wrong", "Quin Wrong"), (2, [3], 3, "Ann Lee", "Ann Lee")]
    assert by_menu[("p1", 2)][0]["members"] == [0, 1] and by_menu[("p2", 4)][1]["members"] == [1, 2, 3]
    assert all(list(q) == list(QUESTION_COLUMNS) for q in questions)
    asked = Counter((q["paper_id"], q["k"]) for q in questions)
    assert asked == {key: 2 for key, v in by_menu.items() if len(v) >= 2} and len(questions) == 20      # a menu of one list is not asked
    for q in questions:
        n = len(by_menu[(q["paper_id"], q["k"])])
        assert sorted(q["shown"]) == list(range(n)) and q["n_options"] == n and q["second"] == {}       # at most 9 lists: no second digit
        assert len(q["first"]["digits"]) == 10 and len(q["first"]["top"]) == 5 and q["n_tokens"] <= 4
        assert not q["token_ids"] or q["first"]["top"][0]["token_id"] == q["token_ids"][0]              # the answer starts at ``first``
    p1 = sorted((q for q in questions if q["paper_id"] == "p1"), key=lambda q: q["order"])
    assert [q["shift"] for q in p1] == [0, 1] and p1[1]["shown"] == p1[0]["shown"][1:] + p1[0]["shown"][:1]   # a rotation
    card = read_run_card(run)
    s = card["settings"]
    assert (s["pool"], s["shard"], s["n_papers"], s["limit"], s["menus"], s["n_orders"]) == ("ordinary", None, 6, None, [2, 4], 2)
    assert "same multiset of people" in s["list_rule"] and "level 1-4" in s["people_rule"]
    assert [e["file"].rsplit("/", 1)[-1] for e in card["inputs"]] == ["papers_tune.jsonl", "mc_choose_lists_v2.txt"]
    assert card["inputs"][0]["sha256"] == s["papers_sha256"][0] and card["inputs"][1]["sha256"] == s["prompt_sha256"]
    assert card["written"]["candidates"] == 24 and card["written"]["lists"] == len(lists) == 27
    assert card["written"]["questions"] == 20 and card["written"]["menus_asked"] == 10 and card["written"]["papers"] == 6
    assert run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer) == run          # complete: nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run_answer(answer_exp("answer_other.yaml", n_orders=1), model=tiny_model, tokenizer=tokenizer)


def test_the_starts_pool_end_to_end(inputs, answer_exp, tokenizer, tiny_model):
    """12 forced starts a paper, menus 4 and 12: the candidates in the order of their first token's probability, each
    with its token ids; a menu of 10 lists or more gets the read-out after the digit 1."""
    run = run_answer(answer_exp(pool="starts", n_candidates=12, menus=[4, 12], tag="s"), model=tiny_model, tokenizer=tokenizer)
    cands, lists, questions = _rows(run, "candidates"), _rows(run, "lists"), _rows(run, "questions")
    assert len(cands) == 6 * 12 and all(list(c) == list(CANDIDATE_COLUMNS) and "gold" not in c for c in cands)
    by_paper = {}
    for c in cands:
        by_paper.setdefault(c["paper_id"], []).append(c)
    for rows in by_paper.values():
        assert [c["candidate"] for c in rows] == list(range(12))
        logps = [c["start"]["logp"] for c in rows]
        assert logps == sorted(logps, reverse=True) and len({c["start"]["text"].strip().lower() for c in rows}) == 12
    assert all(c["pool"] == "starts" and c["sample_index"] is None and c["overhead_tokens"] > 0
               and c["token_ids"][0] == c["start"]["token_id"]
               and tokenizer.decode(c["token_ids"], skip_special_tokens=True) == c["text"] for c in cands)
    assert all(m < r["k"] for r in lists for m in r["members"]) and {r["k"] for r in lists} <= {4, 12}
    for q in questions:
        assert set(q["second"]) == ({"1"} if q["n_options"] >= 10 else set())
        assert sorted(q["shown"]) == list(range(q["n_options"]))
    assert read_run_card(run)["written"]["forward_scorings"] == len({(c["paper_id"], c["text"]) for c in cands})


def test_shards_split_the_papers_and_name_their_runs(answered):
    """Shard i of n answers papers i-1, i-1+n, ... of the input files into the run <tag>-s<i>of<n>; its run card records
    the shard and the inputs' sha256."""
    root, runs, _ = answered
    assert [r.name.split("_", 2)[2] for r in runs] == ["t-s1of2", "t-s2of2"]
    ids = [sorted({c["paper_id"] for c in _rows(r, "candidates")}) for r in runs]
    assert ids == [["p1", "p3", "p5"], ["p2", "p4", "p6"]]
    cards = [read_run_card(r) for r in runs]
    assert [c["settings"]["shard"] for c in cards] == [{"k": 1, "n": 2}, {"k": 2, "n": 2}]
    assert [c["settings"]["n_papers"] for c in cards] == [3, 3]
    assert cards[0]["settings"]["papers_sha256"] == cards[1]["settings"]["papers_sha256"] == [cards[0]["inputs"][0]["sha256"]]
    assert all(is_finished(r) for r in runs)


def test_several_input_files_are_read_one_after_another(inputs, answer_exp, write_rows, input_rows, tokenizer, tiny_model):
    """The run of all papers names three files: their rows follow each other, a shard takes every n-th of the whole, and
    a paper in two files is refused."""
    from shared_core.prompt import open_prompt
    rows = input_rows("build", lambda title, year: open_prompt(tokenizer, title, year))
    write_rows(inputs / "data" / "inputs" / "papers_a.jsonl", rows[:2])
    write_rows(inputs / "data" / "inputs" / "papers_b.jsonl", rows[2:])
    run = run_answer(answer_exp(papers=["papers_b.jsonl", "papers_a.jsonl"]), shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    assert list(dict.fromkeys(c["paper_id"] for c in _rows(run, "candidates"))) == ["p3", "p5", "p1"]     # b's rows, then a's
    assert len(read_run_card(run)["settings"]["papers_sha256"]) == 2
    with pytest.raises(RunConfigError, match="paper p1 is in"):
        run_answer(answer_exp("twice.yaml", papers=["papers_a.jsonl", "papers_tune.jsonl"]), model=tiny_model, tokenizer=tokenizer)


def test_a_stored_question_that_is_not_the_open_question_is_refused(inputs, answer_exp, write_rows, input_rows, tokenizer, tiny_model):
    write_rows(inputs / "data" / "inputs" / "papers_tune.jsonl", input_rows())          # placeholder questions
    with pytest.raises(RunConfigError, match="stored question of paper p1"):
        run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)


def test_a_paper_with_too_few_stored_samples_is_refused(inputs, answer_exp, tokenizer, tiny_model):
    with pytest.raises(ValueError, match="4 stored samples, 5 asked"):
        run_answer(answer_exp(n_candidates=5, menus=[5]), model=tiny_model, tokenizer=tokenizer)


def test_the_pool_never_gets_the_gold_part(inputs, answer_exp, tokenizer, tiny_model, monkeypatch):
    seen = []
    real = pipeline.arms.starts
    monkeypatch.setattr(pipeline.arms, "starts", lambda model, tok, view, *a: seen.append(view) or real(model, tok, view, *a))
    run_answer(answer_exp(pool="starts"), limit=2, model=tiny_model, tokenizer=tokenizer)
    assert len(seen[0]) == 2 and all("gold" not in p and "greedy_text" in p for p in seen[0])


def test_limit_takes_the_first_papers_and_names_a_smoke_run(inputs, answer_exp, tokenizer, tiny_model):
    run = run_answer(answer_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)
    assert run.name.endswith("_t-smoke2") and {c["paper_id"] for c in _rows(run, "candidates")} == {"p1", "p2"}
    assert read_run_card(run)["settings"]["limit"] == 2
    with pytest.raises(ConfigError, match="at least 1"):
        run_answer(answer_exp(), limit=0, model=tiny_model, tokenizer=tokenizer)
