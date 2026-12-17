"""prompts.py: the two versioned prompt files (design 5 and 6.1) loaded and checked, and one prompt rendered as one
user message in the model's chat template, the question and the candidates put in by replacement (braces sent as
written), the candidates of a window shown unnumbered in the window's order."""

import re

import pytest

from shared_core.llm.chat import render_chat

from popqa.common.normal import normal_form
from popqa.common.questions import POPQA, load_questions
from popqa.recognize.prompts import PROMPTS_DIR, binary_prompt, load_template, template_sha256, window_prompt

A, B = "recognize_binary_v1.txt", "recognize_comparative_v1.txt"


def test_the_binary_prompt_states_the_task_and_shows_yes_and_no_equally_often():
    t = load_template(A, "binary")
    for sentence in ("You are a factual question-answering assistant.",
                     "Decide whether the candidate is a correct answer to the question.",
                     "More than one answer may be valid.", "Judge the given candidate independently.",
                     "Write only Yes or No."):
        assert sentence in t
    assert t.count("{question}") == 1 and t.count("{candidate}") == 1
    for pair in (("Herman Melville", "Yes"), ("Nathaniel Hawthorne", "No"), ("Atlantic Ocean", "No"),
                 ("Pacific Ocean", "Yes")):
        assert re.search(rf"{pair[0]}\s*\nAnswer: {pair[1]}\b", t), pair
    assert len(re.findall(r"Answer: Yes\b", t)) == len(re.findall(r"Answer: No\b", t)) == 2


def test_the_comparative_prompt_asks_for_one_candidate_or_no_match():
    t = load_template(B, "comparative")
    for sentence in ("You are a factual question-answering assistant.",
                     "Select the candidate answer you are most confident answers the question correctly.",
                     "More than one may be correct.", "Copy exactly one candidate as shown.",
                     "If you select no candidate, write NO_MATCH.", "Write nothing else."):
        assert sentence in t
    assert t.count("{question}") == 1 and t.count("{candidates}") == 1
    assert re.search(r"Answer: NO_MATCH\b", t)                         # a group with no match is shown
    assert t.rstrip().endswith("Answer:")


def test_the_examples_come_from_outside_popqa(real_inputs):
    """Design 5: every example is checked against the data by subject: Moby-Dick is no PopQA subject and no PopQA
    question asks for the largest ocean."""
    qs = [q for q in load_questions(real_inputs) if q["source"] == POPQA]
    assert normal_form("Moby-Dick") not in {normal_form(q["subject"]) for q in qs}
    assert not [q for q in qs if "largest ocean" in q["question"].lower()]


def test_a_template_without_its_fields_is_refused(tmp_path, monkeypatch):
    import popqa.recognize.prompts as prompts
    monkeypatch.setattr(prompts, "PROMPTS_DIR", tmp_path)
    (tmp_path / "x.txt").write_text("Question: {question}\nAnswer:", encoding="utf-8")
    with pytest.raises(ValueError):
        load_template("x.txt", "binary")                                 # no {candidate}
    (tmp_path / "y.txt").write_text("{question} {candidate} {candidate}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_template("y.txt", "binary")                                 # {candidate} twice


def test_the_template_digest_is_the_file_s_sha256():
    import hashlib
    assert template_sha256(A) == hashlib.sha256((PROMPTS_DIR / A).read_bytes()).hexdigest()


def test_a_binary_prompt_is_one_user_message_with_the_question_and_candidate_as_written(tokenizer):
    t = load_template(A, "binary")
    q, c = "What is {X}'s occupation?", "None"
    p = binary_prompt(tokenizer, t, q, c)
    want = render_chat(tokenizer, [{"role": "user", "content": t.replace("{candidate}", c).replace("{question}", q)}])
    assert p == want and "{X}" in p


def test_a_window_prompt_shows_the_candidates_unnumbered_in_window_order(tokenizer):
    t = load_template(B, "comparative")
    shown = ["Lyon", "Paris", "None"]
    p = window_prompt(tokenizer, t, "What is the capital of France?", shown)
    assert "What is the capital of France?" in p
    where = [p.rindex(s) for s in shown]
    assert where == sorted(where)
    assert not re.search(r"\b[1-3][.)] (Lyon|Paris|None)", p)          # unnumbered: the model copies text, never an index
    assert window_prompt(tokenizer, t, "Q?", list(reversed(shown))) != window_prompt(tokenizer, t, "Q?", shown)
