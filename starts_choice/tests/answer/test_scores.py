"""scores.py: a candidate's forward score is the log probability of its text and the end-of-turn token after the open
question, token by token."""

import pytest

from starts_choice.answer.results import CANDIDATE_COLUMNS
from starts_choice.answer.scores import forward_scores


def test_forward_scores_are_the_log_probability_of_the_text_and_the_end_token(tokenizer, tiny_model):
    torch = pytest.importorskip("torch")
    from shared_core.llm.batching import TURN_END_TOKEN, token_ids
    from shared_core.prompt import open_prompt
    papers = {"a": {"title": "Student Team Learning", "year": 1984}, "b": {"title": "Attention Is All You Need", "year": 2017}}
    answers = [("a", "R. Slavin; N. Madden"), ("b", "A. Vaswani"), ("a", "Ann Lee"), ("b", "")]
    got = forward_scores(tiny_model, tokenizer, papers, answers, batch_size=2)
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    assert len(got) == 4
    for (pid, text), s in zip(answers, got):
        q = token_ids(tokenizer, open_prompt(tokenizer, papers[pid]["title"], papers[pid]["year"]))
        t = token_ids(tokenizer, text) + [end]
        with torch.no_grad():
            logps = tiny_model(input_ids=torch.tensor([q + t])).logits[0].float().log_softmax(-1)
        want = [float(logps[len(q) - 1 + j, tok]) for j, tok in enumerate(t)]
        assert list(s) == ["forward_sum", "forward_mean", "score_tokens", "token_logps"] and set(s) < set(CANDIDATE_COLUMNS)
        assert s["score_tokens"] == len(q) + len(t) and abs(s["forward_sum"] - sum(want)) < 1e-3
        assert abs(s["forward_mean"] - sum(want) / len(t)) < 1e-4
        assert len(s["token_logps"]) == len(t) and s["forward_sum"] == sum(s["token_logps"])   # one per token, the end token last
        assert s["token_logps"] == pytest.approx(want, abs=1e-4)
    assert len(got[3]["token_logps"]) == 1 and got[3]["forward_sum"] == got[3]["forward_mean"]   # an empty answer: the end token
    one_by_one = forward_scores(tiny_model, tokenizer, papers, answers, batch_size=1)
    assert [s["forward_sum"] for s in one_by_one] == pytest.approx([s["forward_sum"] for s in got], abs=1e-3)

