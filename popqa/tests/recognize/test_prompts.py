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


# ── v2 of the comparative prompt (2026-12-17): the smoke run recognize/2026-12-17_qwen3-32b_comparative-k8-v1-smoke5
# found 21 of 33 Qwen3-32B replies written "Answer: <exact option>", which the strict parser rightly reads invalid. v2
# states the reply rule and shows each example's reply exactly as the model must write it; v1 stays as it was. ──

V2 = "recognize_comparative_v2.txt"
V1_SHA256 = "172e322baa8ca2f4fd89caf860bbdeb45fbba8a44dc84a7733156a6d183a33aa"      # v1 as its runs recorded it


def test_v1_is_unchanged_and_renders_as_before(tokenizer):
    assert template_sha256(B) == V1_SHA256
    t = load_template(B, "comparative")
    got = window_prompt(tokenizer, t, "Q?", ["Lyon", "Paris"])
    want = render_chat(tokenizer, [{"role": "user", "content": t.replace("{candidates}", "Lyon\nParis").replace("{question}", "Q?")}])
    assert got == want and t.rstrip().endswith("Answer:")


def test_v2_keeps_the_task_and_adds_the_reply_rule():
    t = load_template(V2, "comparative")
    for sentence in ("You are a factual question-answering assistant.",
                     "Select the candidate answer you are most confident answers the question correctly.",
                     "More than one may be correct.", "Copy exactly one candidate as shown.",
                     "If you select no candidate, write NO_MATCH.", "Write nothing else.",
                     "Your reply must be only one candidate, copied exactly as shown, or NO_MATCH.",
                     'Do not write "Answer:" or any other label, no quotes, and no explanation.'):
        assert sentence in t, sentence
    assert t.count("{question}") == 1 and t.count("{candidates}") == 1
    assert re.findall(r"\{[^}]*\}", t) == ["{question}", "{candidates}"]          # no other placeholder


def test_v2_examples_show_each_reply_exactly_as_the_model_must_write_it():
    """The same out-of-data examples as v1 (one answer, two valid alternatives, no match), each reply alone on the line
    after the reply marker: "Answer:" appears only inside the rule that forbids it, so no example shows a label before
    a reply."""
    t = load_template(V2, "comparative")
    assert t.count("Answer:") == 1 and 'Do not write "Answer:"' in t
    replies = re.findall(r"^Your reply would be the single line:\n(.*)$", t, re.M)
    assert replies == ["Herman Melville", "Pacific Ocean", "NO_MATCH"]
    for shown in (("Nathaniel Hawthorne", "Herman Melville", "Mark Twain"), ("Atlantic Ocean", "Pacific", "Pacific Ocean"),
                  ("Mark Twain", "Jane Austen")):
        assert "Candidate answers:\n" + "\n".join(shown) + "\n" in t
    assert t.count("Who wrote the novel Moby-Dick?") == 2 and t.count("What is the largest ocean on Earth?") == 1


def test_v2_renders_the_window_with_no_placeholder_left_and_ends_with_the_candidates(tokenizer):
    t = load_template(V2, "comparative")
    q, shown = "What is {X}'s occupation?", ["politician", "None"]
    p = window_prompt(tokenizer, t, q, shown)
    want = render_chat(tokenizer, [{"role": "user", "content": t.replace("{candidates}", "politician\nNone").replace("{question}", q)}])
    assert p == want and "{X}" in p and "{question}" not in p and "{candidates}" not in p
    assert t.rstrip().endswith("{candidates}")                 # the reply starts the assistant turn: no label to complete
