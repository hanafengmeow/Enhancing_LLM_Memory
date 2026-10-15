"""C2 = the open-answer contrast (plan v3, section 6.1): the open question with an author list written into
the assistant turn, the true list against real other teams.

Text = the open question (the filter stage's prompt, no "Answer:") + a list in the shared "initial.
surname" format + the end-of-turn token. Positive: the true list; negatives: the same three team-kind
false lists of the prepared item (same size and format). The state is read at every ";" and at the end
token (the same input token in every text, so the difference comes only from the names before it),
averaged over those positions, at every layer. ``contrast`` returns ``pos`` = the true text's state and
``neg`` = the mean over the three false texts, so ``diff = pos - neg`` (4 forward passes).
"""

from __future__ import annotations

import torch

from ....authorship.names import SEPARATOR, format_list
from ....authorship.questions.open import open_messages
from ....llm.batching import token_ids
from ....llm.chat import render_chat
from ....llm.states import hidden_states_at

NAME = "c2"
GROUP = "open_answer"
POSITION = "every ';' of the answer and its end-of-turn token, averaged, at every layer"
DIFF_SCALE = 1.0


def answer_text(names: list[str]) -> str:
    """A list as the answer text, "S. Wu; J. Park; et al." (names.format_list)."""
    return format_list(list(names))


def end_token(tokenizer) -> str:
    """The end-of-turn token the model writes after an answer (the tokenizer's eos, ``<|im_end|>`` for Qwen3)."""
    if not tokenizer.eos_token:
        raise ValueError("the tokenizer has no eos token to end the answer with")
    return tokenizer.eos_token


def separator_positions(tokenizer, prompt_text: str, text: str) -> tuple[list[int], bool]:
    """``(positions, fallback)`` of the text ``prompt + answer + end token``: the index of every token of the
    answer that ends with ";" and of its last token (the end token). A name that ends with a period merges
    with the separator into one token (Qwen3: "S. Wu Jr.; J. Park" -> ..., " Jr", ".;", " J", ...), whose
    state has read the ";" too (audit STE-F12: such a separator used to be missed). ``fallback`` says the
    prompt's own tokens changed when the answer was joined to it (counted and reported; the positions are
    still right)."""
    prompt_ids = token_ids(tokenizer, prompt_text)
    ids = token_ids(tokenizer, text)
    n = len(prompt_ids)
    fallback = ids[:n] != prompt_ids
    sep = SEPARATOR.strip()
    positions = [i for i in range(n, len(ids) - 1) if tokenizer.decode([ids[i]]).strip().endswith(sep)]
    return positions + [len(ids) - 1], fallback


def contrast_texts(tokenizer, paper: dict, item: dict) -> tuple[list[str], list[list[int]], int]:
    """The four texts (true list first, then the three false lists), their read positions, and how many
    fell back."""
    prompt = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    end = end_token(tokenizer)
    options = item["options"]
    lists = [options[item["correct_index"]]] + [o for i, o in enumerate(options) if i != item["correct_index"]]
    texts, positions, n_fallback = [], [], 0
    for names in lists:
        text = prompt + answer_text(names) + end
        pos, fb = separator_positions(tokenizer, prompt, text)
        texts.append(text)
        positions.append(pos)
        n_fallback += int(fb)
    return texts, positions, n_fallback


@torch.no_grad()
def contrast(model, tokenizer, paper: dict, item: dict, batch_size: int = 4) -> dict:
    """``{"pos", "neg", "fallback"}`` of one paper: ``pos`` = the true text's mean state over its read
    positions, ``neg`` = the same averaged over the three false texts; each ``[n_layers, d]`` float32."""
    texts, positions, n_fallback = contrast_texts(tokenizer, paper, item)
    states = [s.mean(dim=0) for s in hidden_states_at(model, tokenizer, texts, positions, batch_size=batch_size)]
    return {"pos": states[0], "neg": torch.stack(states[1:]).mean(dim=0), "fallback": n_fallback}


def contrast_function(model, tokenizer, items: dict[str, dict]):
    """``paper -> contrast dict`` (None when the paper has no team item)."""
    def fn(paper: dict):
        item = items.get(paper["paper_id"])
        return contrast(model, tokenizer, paper, item) if item else None
    return fn
