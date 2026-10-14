"""The generate path under steering (elm.stages.steer.generate) on the tiny random model: the first name
cut, answer rows with the panel, first-name rows, the baseline against a plain generation."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.generation import generate_batch  # noqa: E402
from elm.stages.steer import generate as gen  # noqa: E402
from elm.stages.steer.directions import load_directions  # noqa: E402
from elm.stages.steer.results import ANSWER_KEYS, BASELINE, FIRST_NAME_KEYS  # noqa: E402
from elm.stages.steer.settings import Setting  # noqa: E402


def test_first_name_of():
    assert gen.first_name_of("S. Wu; J. Park") == "S. Wu" and gen.first_name_of(" Ann Adams\nBob") == "Ann Adams"
    assert gen.first_name_of("") == "" and gen.first_name_of(None) == ""


def test_answer_and_first_name_rows(tiny_model, tokenizer, five_papers, toy):
    papers = five_papers[:2]
    prompts = [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers]
    dirs = load_directions([str(toy.vectors)], "qwen3-0.6b", smoke=True)
    s = Setting("real", "c1", "mean", 0, 1, 2.0, "p1_and_generated", 1)
    rows = gen.answer_rows(tiny_model, tokenizer, papers, prompts, s, dirs, max_new_tokens=5, batch_size=1)
    assert [tuple(r) == ANSWER_KEYS for r in rows] == [True, True]
    assert [r["setting_id"] for r in rows] == [s.setting_id] * 2 and [r["batch_id"] for r in rows] == [f"{s.setting_id}:0", f"{s.setting_id}:1"]
    assert all(r["n_tokens"] <= 5 and r["finish_reason"] in ("stop", "length") and r["parse_class"] for r in rows)
    base = gen.answer_rows(tiny_model, tokenizer, papers, prompts, None, None, max_new_tokens=5, batch_size=8)
    plain = generate_batch(tiny_model, tokenizer, prompts, 5)
    assert [r["generated_text"] for r in base] == [g.text for g in plain] and base[0]["setting_id"] == BASELINE
    assert any(r["generated_text"] != b["generated_text"] for r, b in zip(rows, base))      # the push changed something
    names = gen.first_name_rows(tiny_model, tokenizer, papers, prompts, None, None, max_new_tokens=4, batch_size=8)
    assert all(tuple(r) == FIRST_NAME_KEYS and ";" not in r["first_name"] and r["fa1"] in (0, 1) and r["any_true_first"] in (0, 1) for r in names)
    assert names[0]["first_name"] == gen.first_name_of(generate_batch(tiny_model, tokenizer, prompts[:1], 4)[0].text)
    with pytest.raises(ValueError, match="directions"):
        gen.answer_rows(tiny_model, tokenizer, papers, prompts, s, None, 5, 8)
