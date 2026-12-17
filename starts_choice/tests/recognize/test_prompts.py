"""The two prompts (recognize/prompts.py; design sections 5 and 6.1): the design's task sentences word for word, few-shot
examples in the same fields as the query (title, year, then the candidate or the candidate names, then the answer),
Yes and No equally often for scheme A with a less known true author answered Yes and a famous non-author answered No,
multiple, single and zero selections in different positions for scheme B, every example from outside the 9,108
papers; one user message in the model's chat template, the answer starting right after it."""

import re
import unicodedata
from pathlib import Path

import pytest

from shared_core.llm.chat import render_chat

from starts_choice.recognize import prompts

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
BINARY_TASK = ("You are an academic assistant. Determine whether the candidate is one of the authors of the paper "
               "identified by its title and publication year. Answer Yes if so and No otherwise. Write only Yes or No.")
COMPARATIVE_TASK = ("You are an academic assistant. Given the title, year and candidate names, select all authors of "
                    "this paper from the candidates. Order is random. Copy each selected name exactly as shown, once, in "
                    "the order shown. Separate names with a semicolon and a space. If you select nobody, write NO_MATCH. "
                    "Write nothing else.")
BINARY_EXAMPLE = re.compile(r"Title: (.+)\nYear: (\d{4})\nCandidate: (.+)\nAnswer: (Yes|No)\n")
COMPARATIVE_EXAMPLE = re.compile(r"Title: (.+)\nYear: (\d{4})\nCandidate names: (.+)\nAnswer: (.+)\n")


def _text(name):
    return prompts.template_file(name).read_text(encoding="utf-8")


def _normal(title: str) -> str:
    """A title compared without case, accents, punctuation or spacing."""
    t = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def test_the_binary_prompt_holds_the_design_s_task_and_examples():
    """Design 5: two papers, each with one Yes and one No; Kaiming He a Yes for his own paper and a No for the other,
    Geoffrey Hinton (famous, not an author) a No, Llion Jones (less known, an author) a Yes."""
    text = _text("recognize_binary_v1.txt")
    assert text.startswith(BINARY_TASK)
    assert BINARY_EXAMPLE.findall(text) == [
        ("Deep residual learning for image recognition", "2016", "Kaiming He", "Yes"),
        ("Deep residual learning for image recognition", "2016", "Geoffrey Hinton", "No"),
        ("Attention is all you need", "2017", "Kaiming He", "No"),
        ("Attention is all you need", "2017", "Llion Jones", "Yes")]
    assert text.endswith("Now, answer the following question:\nTitle: {title}\nYear: {year}\nCandidate: {candidate}\nAnswer:\n")
    assert [text.count(p) for p in ("{title}", "{year}", "{candidate}")] == [1, 1, 1]


def test_the_comparative_prompt_holds_the_design_s_task_and_its_three_kinds_of_example():
    """Design 6.1: each example's answer copies shown names exactly, once each, in the order shown, joined by "; ",
    or is NO_MATCH; the examples hold a multiple, a single (not the first name) and a zero selection."""
    text = _text("recognize_comparative_v1.txt")
    assert text.startswith(COMPARATIVE_TASK)
    examples = COMPARATIVE_EXAMPLE.findall(text)
    picks = []
    for title, year, shown, answer in examples:
        names = shown.split("; ")
        assert len(set(names)) == len(names) and all(n == n.strip() and ";" not in n for n in names)
        if answer == "NO_MATCH":
            picks.append([])
            continue
        chosen = answer.split("; ")
        positions = [names.index(c) for c in chosen]                       # ValueError: not an exact copy
        assert positions == sorted(set(positions))                        # once each, in the order shown
        picks.append(positions)
    assert any(len(p) >= 2 for p in picks) and [] in picks
    assert any(len(p) == 1 and p[0] != 0 for p in picks)                    # a single pick not at the first place
    assert len({tuple(p) for p in picks if p}) == len([p for p in picks if p])
    assert text.endswith("Now, answer the following question:\nTitle: {title}\nYear: {year}\nCandidate names: {candidates}\n"
                         "Answer:\n")


@pytest.mark.parametrize("name, pattern", [("recognize_binary_v1.txt", BINARY_EXAMPLE),
                                           ("recognize_comparative_v1.txt", COMPARATIVE_EXAMPLE)])
def test_no_example_paper_is_one_of_the_9108(name, pattern):
    """Every example title is checked by its normalised title against the input files (when they are here)."""
    files = sorted((FOLDER / "data" / "inputs").glob("papers_*_v3.jsonl"))
    if len(files) != 3:
        pytest.skip("needs starts_choice/data/inputs/papers_{build,tune,test}_v3.jsonl")
    import json
    titles = {_normal(json.loads(line)["title"]) for f in files for line in f.open(encoding="utf-8")}
    assert len(titles) > 9000
    used = {_normal(m[0]) for m in pattern.findall(_text(name))}
    assert used and not used & titles
    assert _normal("Why men are at higher risk for hepatocellular carcinoma?") in titles          # the check can fail


def test_a_prompt_is_one_user_message_in_the_chat_template(tokenizer):
    """The question's text in the model's chat template as one user message, ending where the answer begins; the title,
    year and candidate filled in, braces in a title kept as they are."""
    fields = {"title": "Student Team Learning {x}", "year": 1984}
    a = prompts.binary_text(prompts.template_file("recognize_binary_v1.txt"), fields, "Ann Lee")
    assert a.endswith("Title: Student Team Learning {x}\nYear: 1984\nCandidate: Ann Lee\nAnswer:\n")
    assert prompts.chat_prompt(tokenizer, a) == render_chat(tokenizer, [{"role": "user", "content": a}])
    b = prompts.comparative_text(prompts.template_file("recognize_comparative_v1.txt"), fields, ["Bo Park", "Ann Lee", "A. Lee"])
    assert b.endswith("Candidate names: Bo Park; Ann Lee; A. Lee\nAnswer:\n")


def test_a_missing_prompt_file_is_refused():
    from shared_core.common.config import ConfigError
    with pytest.raises(ConfigError, match="no prompt file"):
        prompts.template_file("nothing.txt")
