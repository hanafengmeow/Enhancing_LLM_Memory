"""MC contrast (variant A): a 2-option multiple-choice question answered right minus answered wrong.

Four texts per paper, each a complete 2-option question (questions/mc2.py)
wrapped in the chat template with the answer letter already written:
  text 1: options (true, false), answer "A"   <- right
  text 2: options (true, false), answer "B"   <- wrong
  text 3: options (false, true), answer "B"   <- right
  text 4: options (false, true), answer "A"   <- wrong
Position: the LAST token (the answer letter). d = (h1 - h2) + (h3 - h4), so
the letter and the option order cancel out and only "right vs wrong" remains.

Option ``distractor``: which prepared MC item gives the false list (its first
wrong option). The registry (methods/__init__.py) uses same_field_swap for
``one_swap`` (ONE name replaced) and random_field for ``all_swap`` (EVERY name
replaced).
"""

from __future__ import annotations

import torch

from ....authorship.questions.mc2 import mc2_text
from ....authorship.questions.mc4 import mc_messages
from ....llm.chat import render_chat
from ....llm.local import last_token_states
from ...prepare.results import load_mc_items

POSITION = "last token (answer letter)"


def false_list(item: dict) -> list[str]:
    """The first wrong option of a prepared MC item (in A..D order)."""
    return next(opt for i, opt in enumerate(item["options"]) if i != item["correct_index"])


def contrast_text(tokenizer, question_text: str, letter: str) -> str:
    """Prompt + the answer letter already written (for CAA-style vectors)."""
    return render_chat(tokenizer, mc_messages(question_text)) + letter


def mc2_contrast_texts(tokenizer, title: str, year, true_list: list[str], false: list[str]) -> list[str]:
    """The four texts, in the order text 1..4 described above."""
    q_tf = mc2_text(title, year, true_list, false)
    q_ft = mc2_text(title, year, false, true_list)
    return [contrast_text(tokenizer, q_tf, "A"), contrast_text(tokenizer, q_tf, "B"),
            contrast_text(tokenizer, q_ft, "B"), contrast_text(tokenizer, q_ft, "A")]


def mc_diff(model, tokenizer, paper: dict, item: dict) -> torch.Tensor:
    """d = (h1 - h2) + (h3 - h4) for one paper: [n_layers, d] float32."""
    texts = mc2_contrast_texts(tokenizer, paper["title"], paper["year"], paper["authors"], false_list(item))
    h = last_token_states(model, tokenizer, texts)
    return (h[0] - h[1]) + (h[2] - h[3])


def diff_function(model, tokenizer, answers: dict[str, str] | None = None, *, distractor: str):
    """``paper -> diff`` (or None when the paper has no item of ``distractor``)."""
    items = load_mc_items([distractor])[distractor]

    def diff(paper: dict):
        item = items.get(paper["paper_id"])
        return mc_diff(model, tokenizer, paper, item) if item else None
    return diff
