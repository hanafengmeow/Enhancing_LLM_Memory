"""Open names (contrast B): name positions in the replayed answer, and the diff (tiny random model)."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.metrics.recall import Scorer  # noqa: E402
from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.stages.vectors.methods import open_names  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_open_names_positions_and_diff(tiny_model, tokenizer, papers):
    p = papers[0]
    answer = f"{p['authors'][0]}; Zed Qqqnobody; {p['authors'][1]}"
    prompt_text = render_chat(tokenizer, open_messages(p["title"], p["year"]))
    pos_m, pos_h = open_names.name_positions(tokenizer, prompt_text, answer, Scorer(), p["authors"])
    n_prompt = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    assert len(pos_m) == 2 and len(pos_h) == 1 and min(pos_m + pos_h) >= n_prompt
    assert pos_m[0] < pos_h[0] < pos_m[1]                                  # in answer order
    ids = tokenizer(prompt_text + answer, add_special_tokens=False)["input_ids"]
    assert "Zed" in tokenizer.decode(ids[pos_h[0]:pos_h[0] + 2])           # first token of the made-up name
    d = open_names.open_names_diff(tiny_model, tokenizer, p, answer, Scorer())
    assert d.shape == (N_LAYERS, HIDDEN)
    assert open_names.open_names_diff(tiny_model, tokenizer, p, "; ".join(p["authors"]), Scorer()) is None   # nothing hallucinated


def test_diff_function_uses_the_stored_answers(tiny_model, tokenizer, papers):
    p = papers[0]
    diff = open_names.diff_function(tiny_model, tokenizer, {p["paper_id"]: f"{p['authors'][0]}; Zed Qqqnobody"})
    assert diff(p).shape == (N_LAYERS, HIDDEN)
    assert diff(papers[1]) is None                                         # no stored answer
