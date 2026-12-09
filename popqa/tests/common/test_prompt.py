"""The open question byte for byte (docs/designdoc.md): the system message, the question as given plus " Answer
briefly.", in Qwen3's chat template with thinking off."""

from popqa.common.prompt import open_messages, open_prompt

Q = "What is John Finlay's occupation?"


def test_messages_word_for_word():
    assert open_messages(Q) == [
        {"role": "system", "content": "You are a knowledgeable assistant. Answer factually and concisely."},
        {"role": "user", "content": "What is John Finlay's occupation? Answer briefly."}]


def test_braces_in_a_question_are_kept_as_written():
    """The question is put in by replacement, not str.format: a question holding braces is neither refused nor changed."""
    assert open_messages('Who wrote "{x}"?')[1]["content"] == 'Who wrote "{x}"? Answer briefly.'


def test_chat_template_byte_for_byte(tokenizer):
    assert open_prompt(tokenizer, Q) == (
        "<|im_start|>system\nYou are a knowledgeable assistant. Answer factually and concisely.<|im_end|>\n"
        "<|im_start|>user\nWhat is John Finlay's occupation? Answer briefly.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")


# ── the prompt test of 2026-12-09: the ELM, Mallen and combined prompts ───────────────────────────────────────────

import json                                                     # noqa: E402

import pytest                                                   # noqa: E402

from popqa.common.prompt import PROMPTS_DIR, PromptError, examples_for, load_prompt, prompt_file   # noqa: E402

ELM_SYSTEM = "You are a knowledgeable assistant. Answer factually and concisely. Return the answer only, with no additional text."


def test_the_elm_prompt_word_for_word():
    """The ELM open question (core/config/prompts/open_question.json) with "the answer" for the author list."""
    assert open_messages(Q, "open_question_elm.json") == [
        {"role": "system", "content": ELM_SYSTEM},
        {"role": "user", "content": "What is John Finlay's occupation? Return the answer only, with no additional text."}]
    core = json.loads((PROMPTS_DIR.parents[2] / "core" / "config" / "prompts" / "open_question.json").read_text())
    assert ELM_SYSTEM.startswith(core["system"].split(" When asked")[0])        # the first two sentences word for word


def test_the_mallen_prompt_leaves_out_the_question_s_own_relation():
    """Mallen's form: "Q: <question> A: <answer>" examples joined by a blank line, one per relation other than the
    question's own (15 of 16), then "Q: <question> A:"; no system message."""
    msgs = open_messages(Q, "open_question_mallen.json", text_id="popqa:1", relation="occupation")
    assert [m["role"] for m in msgs] == ["user"]
    parts = msgs[0]["content"].split("\n\n")
    assert len(parts) == 16 and parts[-1] == "Q: What is John Finlay's occupation? A:"
    p = load_prompt("open_question_mallen.json")
    shown = [e for e in p["examples"] if f"Q: {e['question']} A: {e['answer']}" in parts]
    assert len(shown) == 15 and "occupation" not in {e["relation"] for e in shown}
    assert len(p["examples"]) == 16 and len({e["relation"] for e in p["examples"]}) == 16


def test_the_examples_order_is_fixed_by_the_text_id_and_differs_between_questions():
    p = load_prompt("open_question_mallen.json")
    a = examples_for(p, "popqa:1", "occupation")
    assert examples_for(p, "popqa:1", "occupation") == a                        # the same every time
    assert examples_for(p, "popqa:2", "occupation") != a and sorted(map(str, examples_for(p, "popqa:2", "occupation"))) == sorted(map(str, a))


def test_a_question_of_another_relation_sees_15_examples_too():
    p = load_prompt("open_question_mallen.json")
    shown = examples_for(p, "witqa:7", "architectural style")
    assert len(shown) == 15 and len(examples_for(p, "witqa:8", "architectural style")) == 15


def test_the_combined_prompt_is_the_elm_instructions_with_mallen_s_examples():
    mallen = open_messages(Q, "open_question_mallen.json", text_id="popqa:1", relation="occupation")
    combined = open_messages(Q, "open_question_combined.json", text_id="popqa:1", relation="occupation")
    assert combined[0] == {"role": "system", "content": ELM_SYSTEM}
    assert combined[1]["content"] == "Return the answer only, with no additional text.\n\n" + mallen[0]["content"]


def test_no_example_is_one_of_the_smoke_texts_or_asked_twice(inputs):
    from popqa.common.answer_run import run_texts
    smoke = {t["question"] for t in run_texts(200, None)}
    for name in ("open_question_mallen.json", "open_question_combined.json"):
        assert not {e["question"] for e in load_prompt(name)["examples"]} & smoke


def test_a_few_shot_prompt_without_a_text_id_is_refused():
    with pytest.raises(PromptError, match="text id"):
        open_messages(Q, "open_question_mallen.json")


def test_an_unknown_prompt_file_is_refused():
    with pytest.raises(PromptError):
        prompt_file("no_such.json")
    with pytest.raises(PromptError):
        prompt_file("../prompts/open_question.json/../x.json")


def test_the_outside_examples_are_the_combined_prompt_s_form_and_no_question_of_the_data(inputs):
    """Option B (user, 2026-12-09): the combined prompt with 16 facts from outside the data, one per PopQA relation; no
    example's question is a question of the four files, and the two capital examples' inverse questions are not asked
    either (Munich is not asked as a capital, Andalusia's capital is not asked), so no question is shown with its
    answer."""
    from popqa.common.questions import load_questions
    out = load_prompt("open_question_combined_outside.json")
    comb = load_prompt("open_question_combined.json")
    assert {k: out[k] for k in ("system", "instruction", "template", "join")} == \
           {k: comb[k] for k in ("system", "instruction", "template", "join")}
    assert {e["relation"] for e in out["examples"]} == {e["relation"] for e in comb["examples"]}
    asked = {q["question"] for q in load_questions(inputs / "data" / "inputs")}
    assert not {e["question"] for e in out["examples"]} & asked
    by = {e["relation"]: e for e in out["examples"]}
    assert f"What is {by['capital']['answer']} the capital of?" not in asked
    assert f"What is the capital of {by['capital of']['answer']}?" not in asked


def test_the_option_b_prompt_of_the_full_runs_byte_for_byte(tokenizer):
    """The prompt every full GPU run asks (open_question_combined_outside.json), rendered for one real question
    (witqa:1, relation capital: the capital example is left out, the other 15 in its text id's order), in Qwen3's chat
    template with thinking off. Code review P3, 2026-12-09: the design said this was tested byte for byte."""
    shots = [("Who is the author of Moby-Dick?", "Herman Melville"), ("What is Marie Curie's occupation?", "physicist"),
             ("In what city was Albert Einstein born?", "Ulm"), ("Who is the mother of Louis XIV?", "Anne of Austria"),
             ("What sport does Serena Williams play?", "tennis"), ("What color is chlorophyll?", "green"),
             ("What is the religion of Pope Francis?", "Catholic Church"), ("Who is the father of Charles Darwin?", "Robert Darwin"),
             ("What genre is Metallica?", "heavy metal"), ("Who was the composer of The Four Seasons?", "Antonio Vivaldi"),
             ("Who was the screenwriter for Chinatown?", "Robert Towne"), ("In what country is Machu Picchu?", "Peru"),
             ("Who was the producer of The Godfather?", "Albert S. Ruddy"), ("Who was the director of Psycho?", "Alfred Hitchcock"),
             ("What is Seville the capital of?", "Andalusia")]
    user = "\n\n".join(["Return the answer only, with no additional text.", *(f"Q: {q} A: {a}" for q, a in shots),
                        "Q: What is the capital of Tattnall County? A:"])
    assert open_prompt(tokenizer, "What is the capital of Tattnall County?", "open_question_combined_outside.json",
                       "witqa:1", "capital") == (
        "<|im_start|>system\nYou are a knowledgeable assistant. Answer factually and concisely. Return the answer only, "
        "with no additional text.<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_a_capitalised_relation_name_does_not_leave_out_its_example():
    """A property of the full runs (code review P2, 2026-12-09), recorded, not changed while they run: the left-out
    example is found by the exact relation name, so EntityQA's capitalised names ("Occupation") leave none out (1,044
    of its 2,877 texts are shown their own relation's example), and one is dropped by the text id instead."""
    p = load_prompt("open_question_combined_outside.json")
    shown = examples_for(p, "entityqa:1444", "Occupation")
    assert len(shown) == 15 and "occupation" in {e["relation"] for e in shown}


def test_how_many_entityqa_texts_see_their_own_relation_s_example(inputs):
    """The count the design records (code review P2, 2026-12-09): 1,044 of EntityQA's 2,877 texts."""
    from popqa.common.questions import load_questions, method_view, texts
    p = load_prompt("open_question_combined_outside.json")
    ts = [t for t in texts([method_view(q) for q in load_questions(inputs / "data" / "inputs")]) if t["text_id"].startswith("entityqa:")]
    own = sum(1 for t in ts if t["relation"].lower() in {e["relation"] for e in examples_for(p, t["text_id"], t["relation"])})
    assert (len(ts), own) == (2877, 1044)
