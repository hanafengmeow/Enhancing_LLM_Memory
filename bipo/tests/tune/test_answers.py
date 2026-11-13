"""One setting's answers on the tiny model: one scored row per paper in order; a zero-length push gives the baseline's
answers; a push changes them; the row's panel is the panel of its text."""

import pytest

torch = pytest.importorskip("torch")
from shared_core.authorship.metrics.panel import panel  # noqa: E402

from bipo.tune.answers import answer_rows  # noqa: E402

X = ("<|im_start|>user\nWho are the authors of paper {i}?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
PAPERS = [{"paper_id": f"p{i}", "group": "known", "block_id": i, "citation_bin": "0-2", "x_text": X.format(i=i),
           "authors": ["Ann Lee", "Bo Park"]} for i in range(3)]


def test_rows_in_order_scored_by_the_panel(tokenizer, tiny_model):
    rows = answer_rows(tiny_model, tokenizer, "baseline", PAPERS, None, 1, 2, 6)
    assert [r["paper_id"] for r in rows] == ["p0", "p1", "p2"] and {r["setting"] for r in rows} == {"baseline"}
    for r in rows:
        p = panel(["Ann Lee", "Bo Park"], r["text"], r["finish_reason"])
        assert (r["m"], r["h"], r["n_names"], r["parse_class"]) == (p["m"], p["h"], p["n_names"], p["parse_class"])


def test_a_zero_push_is_the_baseline_and_a_push_changes_the_answers(tokenizer, tiny_model):
    base = answer_rows(tiny_model, tokenizer, "baseline", PAPERS, None, 1, 2, 6)
    zero = answer_rows(tiny_model, tokenizer, "z", PAPERS, (torch.ones(32) / 32 ** 0.5, 0.0), 1, 2, 6)
    big = answer_rows(tiny_model, tokenizer, "b", PAPERS, (torch.ones(32) / 32 ** 0.5, 50.0), 1, 2, 6)
    assert [r["text"] for r in zero] == [r["text"] for r in base]
    assert [r["text"] for r in big] != [r["text"] for r in base]


def test_the_push_goes_to_every_position_of_the_layer_at_the_asked_length(tokenizer, tiny_model, monkeypatch):
    import bipo.tune.answers as answers
    seen = {}
    real = answers.generate_batch

    def spy(model, tok, prompts, max_new_tokens, steer=None, batch_size=8):
        seen.update(steer=steer, batch_size=batch_size, max_new_tokens=max_new_tokens)
        return real(model, tok, prompts, max_new_tokens, steer=steer, batch_size=batch_size)
    monkeypatch.setattr(answers, "generate_batch", spy)
    direction = torch.ones(32) / 32 ** 0.5
    answer_rows(tiny_model, tokenizer, "b", PAPERS, (direction, 2.5), 2, 3, 6)
    s = seen["steer"]
    assert (s.layer, s.mode, s.alpha_abs, seen["batch_size"], seen["max_new_tokens"]) == (2, "all", 2.5, 3, 6)
    assert torch.equal(s.vectors, direction)
    answer_rows(tiny_model, tokenizer, "baseline", PAPERS, None, 2, 3, 6)
    assert seen["steer"] is None
