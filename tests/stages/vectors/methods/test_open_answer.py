"""C2 = the open-answer contrast (elm.stages.vectors.methods.open_answer) on real team items and the tiny
random model: the four texts, the ";" and end-token positions, pos / neg against single runs."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.llm.batching import token_ids  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.states import hidden_states_at  # noqa: E402
from elm.stages.vectors.methods import open_answer  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_texts_and_positions_are_the_separators_and_the_end_token(tokenizer, five_papers, team_items):
    p = five_papers[0]
    item = team_items[0][p["paper_id"]]
    texts, positions, n_fallback = open_answer.contrast_texts(tokenizer, p, item)
    prompt = render_chat(tokenizer, open_messages(p["title"], p["year"]))
    n_prompt = len(token_ids(tokenizer, prompt))
    assert len(texts) == len(positions) == 4 and n_fallback == 0
    assert texts[0] == prompt + open_answer.answer_text(item["options"][0]) + "<|im_end|>"
    for text, pos, names in zip(texts, positions, item["options"]):
        ids = token_ids(tokenizer, text)
        assert len(pos) == min(len(names), 8) and min(pos) >= n_prompt and pos[-1] == len(ids) - 1   # one ";" per name but the last, + the end
        assert [tokenizer.decode([ids[i]]).strip() for i in pos[:-1]] == [";"] * (len(pos) - 1)
        assert ids[pos[-1]] == tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert open_answer.separator_positions(tokenizer, "Hello wor", "Hello world; x<|im_end|>")[1]     # a changed prompt is flagged


def test_a_separator_merged_with_a_period_is_still_read(tokenizer, five_papers):
    """Audit STE-F12: after a name that ends with a period the tokenizer writes ".;" as one token; its state has
    read the ";", so it is a read position like a plain ";" (it used to be missed)."""
    p = five_papers[0]
    prompt = render_chat(tokenizer, open_messages(p["title"], p["year"]))
    text = prompt + open_answer.answer_text(["S. Wu Jr.", "J. Park", "K. Lee"]) + "<|im_end|>"
    pos, fallback = open_answer.separator_positions(tokenizer, prompt, text)
    ids = token_ids(tokenizer, text)
    assert [tokenizer.decode([ids[i]]) for i in pos[:-1]] == [".;", ";"] and pos[-1] == len(ids) - 1 and not fallback


def test_contrast_equals_single_runs(tiny_model, tokenizer, five_papers, team_items):
    p = five_papers[1]
    item = team_items[0][p["paper_id"]]
    c = open_answer.contrast(tiny_model, tokenizer, p, item)
    assert c["pos"].shape == c["neg"].shape == (N_LAYERS, HIDDEN) and torch.isfinite(c["neg"]).all()
    texts, positions, _ = open_answer.contrast_texts(tokenizer, p, item)
    states = [hidden_states_at(tiny_model, tokenizer, [t], [pos])[0].mean(dim=0) for t, pos in zip(texts, positions)]
    assert torch.allclose(c["pos"], states[0], atol=1e-4)
    assert torch.allclose(c["neg"], torch.stack(states[1:]).mean(dim=0), atol=1e-4)
    assert open_answer.DIFF_SCALE == 1.0
    assert open_answer.contrast_function(tiny_model, tokenizer, {})(p) is None
