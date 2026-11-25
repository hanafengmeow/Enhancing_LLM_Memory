"""The selectors' parts: a pool's distinct answers, the choice question's options, and the forward score."""

import pytest

from starts_choice.answer.selectors import choice_items, distinct, forward_scores


def test_distinct_answers_merge_spelling_variants_and_drop_answers_without_a_name():
    cands = [{"text": "Ann Smith; Bo Jones", "finish_reason": None}, {"text": "A. Smith; B. Jones", "finish_reason": None},
             {"text": "", "finish_reason": None}, {"text": "Cy Brown", "finish_reason": None},
             {"text": "I cannot provide the authors of this paper.", "finish_reason": "stop"}]
    ds = distinct(cands)
    assert [(d["text"], d["count"], d["members"]) for d in ds] == [("Ann Smith; Bo Jones", 2, [0, 1]), ("Cy Brown", 1, [3])]
    assert ds[0]["key"] == ["smith_a", "jones_b"] and distinct([]) == []


def test_options_are_taken_by_count_then_first_written_up_to_the_cap():
    answers = [{"text": f"Name{k} Person{k}", "finish_reason": None, "count": c} for k, c in enumerate([1, 3, 1, 2])]
    item = choice_items({"paper_id": "p", "title": "T", "year": 1}, "starts@8", answers, 3)
    assert item["answer_index"] == [1, 3, 0] and item["item_id"] == "p|starts@8" and len(item["options"]) == 3
    assert item["options"][0] == ["N. Person1"] and (item["title"], item["year"]) == ("T", 1)


def test_look_alike_options_are_left_out():
    long = "; ".join(f"Person{k} Name" for k in range(9))
    answers = [{"text": long + "; Extra One", "finish_reason": None, "count": 2},
               {"text": long + "; Extra Two", "finish_reason": None, "count": 1},
               {"text": "Cy Brown", "finish_reason": None, "count": 1}]
    item = choice_items({"paper_id": "p", "title": "T", "year": 1}, "starts@8", answers, 8)
    assert item["answer_index"] == [0, 2]
    assert choice_items({"paper_id": "p", "title": "T", "year": 1}, "starts@8", answers[:2], 8) is None     # one option left
    assert choice_items({"paper_id": "p", "title": "T", "year": 1}, "starts@8", [], 8) is None


def test_forward_scores_are_the_log_probability_of_the_text_and_the_end_token(tokenizer, tiny_model):
    torch = pytest.importorskip("torch")
    from shared_core.llm.batching import TURN_END_TOKEN, token_ids
    from shared_core.prompt import open_prompt
    papers = {"a": {"title": "Student Team Learning", "year": 1984}, "b": {"title": "Attention Is All You Need", "year": 2017}}
    answers = [("a", "R. Slavin; N. Madden"), ("b", "A. Vaswani"), ("a", "Ann Lee")]
    got = forward_scores(tiny_model, tokenizer, papers, answers, batch_size=2)
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    for (pid, text), s in zip(answers, got):
        q = token_ids(tokenizer, open_prompt(tokenizer, papers[pid]["title"], papers[pid]["year"]))
        t = token_ids(tokenizer, text) + [end]
        with torch.no_grad():
            logps = tiny_model(input_ids=torch.tensor([q + t])).logits[0].float().log_softmax(-1)
        want = sum(float(logps[len(q) - 1 + j, tok]) for j, tok in enumerate(t))
        assert s["tokens"] == len(q) + len(t) and abs(s["forward_sum"] - want) < 1e-3
        assert abs(s["forward_mean"] - want / len(t)) < 1e-4
        assert list(s) == ["forward_sum", "forward_mean", "tokens", "token_logps"]       # the tune run's keys first
        assert len(s["token_logps"]) == len(t) and s["forward_sum"] == sum(s["token_logps"])     # one per token, the end token last
        assert s["token_logps"] == pytest.approx([float(logps[len(q) - 1 + j, tok]) for j, tok in enumerate(t)], abs=1e-4)
