"""The answer step end to end on the tiny random model: the rows it writes, the run card, the shards, the experiment
file's checks and the test part's rules."""

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, is_finished, read_run_card

from starts_choice.answer import pipeline
from starts_choice.answer.pipeline import load_experiment, prefix_pools, run_answer


def _rows(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def test_the_test_experiment_holds_the_setting_fixed_on_tune():
    """config/experiments/answer_test_v3.yaml: the values of the tune run (experimental/config/routes_all_bins.yaml),
    none changed (designdoc.md: fixed before the test)."""
    exp = load_experiment("answer_test_v3.yaml")
    assert (exp["part"], exp["model"], exp["tag"], exp["papers"]) == ("test", "qwen3-32b", "test-v3", "papers_test_v3.jsonl")
    assert (exp["n_starts"], exp["n_ordinary"], exp["max_new_tokens"], exp["batch_size"], exp["seed"]) == (32, 32, 96, 32, 11)
    assert (exp["choice_orders"], exp["choice_max_options"], exp["prefix_ks"], exp["choice_ks"]) == (2, 8, [8, 16, 32], [8])
    assert exp["choice_template"] == ("Which of the following is the author list of the paper titled \"{title}\" ({year})?"
                                      "\n\n{options}\n\nAnswer with one letter ({letters}) only.")


@pytest.mark.parametrize("change, message", [
    ({"prefix_kz": [2]}, "unknown keys"), ({"step": "evaluate"}, "step"), ({"part": "build"}, "part"),
    ({"n_starts": 0}, "n_starts"), ({"batch_size": True}, "batch_size"), ({"seed": "x"}, "seed"),
    ({"choice_max_options": 9}, "choice_max_options"), ({"prefix_ks": [2, 8]}, "prefix_ks"), ({"prefix_ks": [2, 2]}, "prefix_ks"),
    ({"choice_ks": [3]}, "choice_ks"), ({"choice_template": ""}, "choice_template"), ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(answer_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(answer_exp(**change))


def test_a_missing_key_is_refused(answer_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(answer_exp(drop=("seed",)))


def test_prefix_pools_cut_each_pool_and_refuse_a_short_one():
    got = {"starts": {"p": {"overhead_tokens": 7, "candidates": [{"text": str(i)} for i in range(4)]}}}
    out = prefix_pools(got, [2, 4])
    assert list(out) == ["starts@2", "starts@4"] and [c["text"] for c in out["starts@2"]["p"]["candidates"]] == ["0", "1"]
    assert out["starts@4"]["p"]["overhead_tokens"] == 7
    with pytest.raises(RunConfigError, match="fewer than 5"):
        prefix_pools(got, [5])


def test_run_end_to_end(inputs, answer_exp, tokenizer, tiny_model):
    run = run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)
    assert is_finished(run) and run.name.endswith("_qwen3-32b_t") and (run / "README.md").exists()
    cands, answers, choices = _rows(run, "candidates"), _rows(run, "answers"), _rows(run, "choices")
    assert len(cands) == 6 * 2 * (2 + 4)                       # 6 papers, 2 arms, pools of 2 and 4
    assert {c["arm"] for c in cands} == {"ordinary@2", "ordinary@4", "starts@2", "starts@4"}
    assert all("gold" not in c and c["prompt_tokens"] > 0 and c["cue"] is None for c in cands)
    ordinary = [c for c in cands if c["arm"] == "ordinary@4"]
    assert all(c["sample_index"] == c["candidate"] and c["start"] is None and c["overhead_tokens"] == 0 for c in ordinary)
    assert [c["text"] for c in ordinary if c["paper_id"] == "p1"] == ["Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee"]
    starts = [c for c in cands if c["arm"] == "starts@4"]
    assert all(c["start"]["rank"] >= 1 and c["overhead_tokens"] > 0 and "sample_index" not in c for c in starts)
    by_paper = {}
    for c in starts:
        by_paper.setdefault(c["paper_id"], []).append(c["start"])
    assert all([s["logp"] for s in v] == sorted((s["logp"] for s in v), reverse=True) for v in by_paper.values())
    assert [c for c in cands if c["arm"] == "starts@2"] == [{**c, "arm": "starts@2"} for c in starts if c["candidate"] < 2]
    tune_keys = ["paper_id", "candidate", "arm", "text", "finish_reason", "prompt_tokens", "new_tokens", "start", "cue"]
    assert all(list(c) == [*tune_keys, "overhead_tokens", "token_ids"] for c in starts)          # the tune run's keys, then the new one
    assert all(list(c) == [*tune_keys, "sample_index", "overhead_tokens"] for c in ordinary)     # stored samples hold no token ids
    assert all(c["token_ids"][0] == c["start"]["token_id"] and tokenizer.decode(c["token_ids"], skip_special_tokens=True) == c["text"]
               for c in starts)
    greedy = [a for a in answers if a["arm"] == "greedy"]
    assert {a["paper_id"] for a in greedy} == {"p1", "p2", "p3", "p5", "p6"}        # p4's stored answer is a refusal: no name
    assert all(list(a) == ["paper_id", "arm", "answer", "key", "text", "finish_reason", "count", "members", "overhead_tokens",
                           "forward_sum", "forward_mean", "tokens", "token_logps"] for a in answers)
    assert all(a["forward_sum"] == sum(a["token_logps"]) and len(a["token_logps"]) >= 2 for a in answers)     # text tokens + the end token
    p1 = [a for a in answers if a["paper_id"] == "p1" and a["arm"] == "ordinary@4"]
    assert [(a["text"], a["count"], a["members"]) for a in p1] == [("Ann Lee; Bo Park", 2, [0, 1]), ("Quin Wrong", 1, [2]), ("Ann Lee", 1, [3])]
    assert {c["arm"] for c in choices} <= {"ordinary@2", "starts@2"}                 # asked at 2 only
    asked = {c["paper_id"] for c in choices if c["arm"] == "ordinary@2"}
    assert asked == {"p2", "p4", "p5", "p6"}                  # p1 and p3: one distinct answer among the first 2, no question
    p2 = next(c for c in choices if c["paper_id"] == "p2" and c["arm"] == "ordinary@2")
    assert p2["answer_index"] == [0, 1] and len(p2["orders"]) == len(p2["order_choices"]) == 2 and "tie" in p2
    assert abs(sum(p2["probs"]) - 1) < 1e-9 and p2["chosen"] in (0, 1)
    assert list(p2) == ["paper_id", "arm", "answer_index", "probs", "orders", "order_choices", "mass", "prompt_tokens", "tie", "chosen",
                        "order_probs", "order_token_probs"]
    for c in choices:                         # the averaged probabilities are the raw read-outs', renormalised per order
        again = [0.0] * len(c["answer_index"])
        for order, raw, mass in zip(c["orders"], c["order_probs"], c["mass"]):
            assert sum(raw) == pytest.approx(mass)
            for pos, opt in enumerate(order):
                again[opt] += raw[pos] / sum(raw) / len(c["orders"])
        assert again == pytest.approx(c["probs"]) and all(isinstance(t, dict) and t for t in c["order_token_probs"])
    card = read_run_card(run)
    s = card["settings"]
    assert (s["part"], s["shard"], s["n_papers"], s["limit"]) == ("tune", None, 6, None)
    assert card["inputs"][0]["sha256"] == s["papers_sha256"] and card["inputs"][0]["file"].endswith("papers_tune.jsonl")
    assert card["written"]["candidates"] == len(cands) and card["written"]["papers"] == 6
    assert set(card["written"]["arm_tokens"]) == {"ordinary@2", "ordinary@4", "starts@2", "starts@4"}
    assert run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer) == run          # complete: nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run_answer(answer_exp("answer_other.yaml", choice_orders=1), model=tiny_model, tokenizer=tokenizer)


def test_shards_split_the_papers_and_name_their_runs(answered):
    """Shard i of n answers papers i-1, i-1+n, ... of the input file into the run <tag>-s<i>of<n>; its run card records
    the shard, the part and the input's sha256."""
    root, runs, _ = answered
    assert [r.name.split("_", 2)[2] for r in runs] == ["t-s1of2", "t-s2of2"]
    ids = [sorted({c["paper_id"] for c in _rows(r, "candidates")}) for r in runs]
    assert ids == [["p1", "p3", "p5"], ["p2", "p4", "p6"]]
    cards = [read_run_card(r) for r in runs]
    assert [c["settings"]["shard"] for c in cards] == [{"k": 1, "n": 2}, {"k": 2, "n": 2}]
    assert [c["settings"]["n_papers"] for c in cards] == [3, 3] and all(c["settings"]["part"] == "tune" for c in cards)
    assert cards[0]["settings"]["papers_sha256"] == cards[1]["settings"]["papers_sha256"] == cards[0]["inputs"][0]["sha256"]
    assert all(is_finished(r) for r in runs)


def test_a_stored_question_that_is_not_the_open_question_is_refused(inputs, answer_exp, write_rows, input_rows, tokenizer, tiny_model):
    write_rows(inputs / "data" / "inputs" / "papers_tune.jsonl", input_rows())          # placeholder questions
    with pytest.raises(RunConfigError, match="stored question of paper p1"):
        run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)


def test_the_arms_never_get_the_gold_part(inputs, answer_exp, tokenizer, tiny_model, monkeypatch):
    seen = []
    real = pipeline.arms.starts
    monkeypatch.setattr(pipeline.arms, "starts", lambda model, tok, view, *a: seen.append(view) or real(model, tok, view, *a))
    run_answer(answer_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)
    assert len(seen[0]) == 2 and all("gold" not in p and "greedy_text" in p for p in seen[0])


def test_limit_takes_the_first_papers_and_names_a_smoke_run(inputs, answer_exp, tokenizer, tiny_model):
    run = run_answer(answer_exp(), limit=2, model=tiny_model, tokenizer=tokenizer)
    assert run.name.endswith("_t-smoke2") and {c["paper_id"] for c in _rows(run, "candidates")} == {"p1", "p2"}
    with pytest.raises(ConfigError, match="at least 1"):
        run_answer(answer_exp(), limit=0, model=tiny_model, tokenizer=tokenizer)


def test_the_test_part_is_answered_once(inputs, answer_exp, tokenizer, tiny_model, monkeypatch):
    """designdoc.md: the test part is run once. No --limit; a second run of papers a complete run of another name
    already answered is refused; another shard of the same sharding holds other papers and may run."""
    exp = answer_exp(part="test", papers="papers_test.jsonl")
    with pytest.raises(ConfigError, match="no --limit"):
        run_answer(exp, limit=2, model=tiny_model, tokenizer=tokenizer)
    first = run_answer(exp, shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(first)["settings"]["part"] == "test"
    with pytest.raises(RunConfigError, match="already answered these test papers"):
        run_answer(exp, shard=(1, 2), tag="again", model=tiny_model, tokenizer=tokenizer)      # the same shard, another name
    with pytest.raises(RunConfigError, match="already answered these test papers"):
        run_answer(exp, model=tiny_model, tokenizer=tokenizer)                                 # the whole file holds shard 1's papers
    for other in ((1, 3), (2, 3), (3, 3), (2, 4)):                                             # another shard count n: its shards
        with pytest.raises(RunConfigError, match="already answered these test papers"):        # overlap the complete run's papers
            run_answer(exp, shard=other, model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setenv("ELM_RUN_DATE", "2031-01-01")                                           # the same shard on another day
    with pytest.raises(RunConfigError, match="already answered these test papers"):
        run_answer(exp, shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.delenv("ELM_RUN_DATE")
    second = run_answer(exp, shard=(2, 2), model=tiny_model, tokenizer=tokenizer)              # the sibling shard
    assert is_finished(second) and run_answer(exp, shard=(1, 2), model=tiny_model, tokenizer=tokenizer) == first
    tune = run_answer(answer_exp("answer_tune.yaml", tag="tune"), model=tiny_model, tokenizer=tokenizer)   # tune: no such rule
    assert is_finished(run_answer(answer_exp("answer_tune.yaml", tag="tune2"), model=tiny_model, tokenizer=tokenizer)) and is_finished(tune)


def test_an_input_row_of_another_part_is_refused(inputs, answer_exp, tokenizer, tiny_model):
    with pytest.raises(RunConfigError, match="is of part 'test'"):
        run_answer(answer_exp(papers="papers_test.jsonl"), model=tiny_model, tokenizer=tokenizer)
