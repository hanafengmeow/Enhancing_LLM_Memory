"""C1 = CAA: the 2-option multiple-choice contrast (plan v3, section 6.1; built as in Rimsky et al. 2024).

For a build paper and each of the three team-kind false lists of its prepared item (mc_team.jsonl):
the 2-option question (config/prompts/mc_2option.txt, the real title, both options in the shared
"initial. surname" format of authorship/names.py), wrapped in the chat template with the answer letter
already written as the first token of the assistant turn, four texts:
  text 1: options (true, false), answer "A"   <- right
  text 2: options (true, false), answer "B"   <- wrong
  text 3: options (false, true), answer "B"   <- right
  text 4: options (false, true), answer "A"   <- wrong
The state is read at the letter (the last token) at every layer. Per false list the difference is
(h1 - h2) + (h3 - h4), so the letter and the option order cancel; the paper's difference is the mean
over its three false lists (12 forward passes). ``contrast`` returns ``pos`` = the mean state of the
right texts and ``neg`` = the mean state of the wrong texts, so ``diff = 2 * (pos - neg)``.
"""

from __future__ import annotations

import torch

from ....authorship.names import format_list
from ....authorship.questions.mc2 import mc2_text
from ....authorship.questions.mc4 import mc_messages
from ....llm.chat import render_chat
from ....llm.states import hidden_states_at

NAME = "c1"
GROUP = "caa"
POSITION = "the answer letter (the last token), at every layer"
DIFF_SCALE = 2.0                  # (h1 - h2) + (h3 - h4) = 2 * (mean of right - mean of wrong)
LETTERS = ("A", "B")
RIGHT = (True, False, True, False)   # text 1..4: which carry the right letter


def option_text(names: list[str]) -> str:
    """One option in the shared format ("S. Wu; J. Park; et al."); passed to the prompt as one piece so the
    question's own ", " join leaves it unchanged."""
    return format_list(list(names))


def question_text(title: str, year, option_a: list[str], option_b: list[str]) -> str:
    return mc2_text(title, year, [option_text(option_a)], [option_text(option_b)])


def contrast_text(tokenizer, question: str, letter: str) -> str:
    """The question in the chat template with the answer letter written as the first assistant token."""
    return render_chat(tokenizer, mc_messages(question)) + letter


def contrast_texts(tokenizer, title: str, year, true_list: list[str], false_list: list[str]) -> list[str]:
    """The four texts of one false list, in the order text 1..4 of the module docstring."""
    q_tf = question_text(title, year, true_list, false_list)
    q_ft = question_text(title, year, false_list, true_list)
    return [contrast_text(tokenizer, q_tf, "A"), contrast_text(tokenizer, q_tf, "B"),
            contrast_text(tokenizer, q_ft, "B"), contrast_text(tokenizer, q_ft, "A")]


def false_lists(item: dict) -> list[list[str]]:
    """The three false lists of a team item (its options after the true one)."""
    options = item["options"]
    return [opt for i, opt in enumerate(options) if i != item["correct_index"]]


@torch.no_grad()
def contrast(model, tokenizer, paper: dict, item: dict, batch_size: int = 12) -> dict:
    """``{"pos", "neg", "fallback"}`` of one paper: ``pos`` / ``neg`` = ``[n_layers, d]`` float32, the mean
    state at the letter over the right / wrong texts of every false list; ``fallback`` = 0 (the letter
    is appended as text and tokenised with the prompt; nothing can fall back here)."""
    true_list = item["options"][item["correct_index"]]
    texts = [t for false in false_lists(item) for t in contrast_texts(tokenizer, paper["title"], paper["year"], true_list, false)]
    states = hidden_states_at(model, tokenizer, texts, batch_size=batch_size)          # 4 per false list, [1, L, d]
    h = torch.stack([s[0] for s in states])                                             # [4 * n_false, L, d]
    right = torch.tensor([RIGHT[i % 4] for i in range(h.shape[0])])
    return {"pos": h[right].mean(dim=0), "neg": h[~right].mean(dim=0), "fallback": 0}


def contrast_function(model, tokenizer, items: dict[str, dict]):
    """``paper -> contrast dict`` (None when the paper has no team item)."""
    def fn(paper: dict):
        item = items.get(paper["paper_id"])
        return contrast(model, tokenizer, paper, item) if item else None
    return fn
