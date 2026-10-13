"""The 4-option multiple-choice question: the old team's recognition prompt
(config/prompts/mc_recognition.txt), the shuffles of its options, and how the
chosen letter is read (from the text, or from first-token logprobs).

An MC question is sent as a single user message (no system message); a local
model gets it wrapped in its chat template (llm/chat.py).
"""

from __future__ import annotations

import math
import random
import re

from ...common.config import read_prompt

LETTERS4 = ("A", "B", "C", "D")
PROMPT_FILE = "mc_recognition.txt"

_LETTER = re.compile(r"\b([A-D])\b")


def join_names(names: list[str]) -> str:
    """How an option is printed inside an MC question (same as the old team)."""
    return ", ".join(names)


def mc4_text(title: str, year, options: list[list[str]]) -> str:
    """4-option question text; ``options`` are 4 author lists in A..D order."""
    assert len(options) == 4
    return read_prompt(PROMPT_FILE).format(
        title=title, year=year,
        option_a=join_names(options[0]), option_b=join_names(options[1]),
        option_c=join_names(options[2]), option_d=join_names(options[3]),
    )


def mc_messages(question_text: str) -> list[dict]:
    """An MC question is sent as a single user message (no system message)."""
    return [{"role": "user", "content": question_text}]


# ── shuffles ─────────────────────────────────────────────────────────────────

def shuffle_order(seed, paper_id: str, mode: str, k: int, correct_index: int) -> list[int]:
    """Option order for shuffle ``k``: a list of original option indexes in
    the order shown. ``k = 0`` keeps the stored A..D order; ``k >= 1`` is a
    seeded permutation in which the correct option moves to a new letter."""
    order = list(range(4))
    if k == 0:
        return order
    # The no-title control must show exactly what random_field shows (same
    # options in the same order), so it uses random_field's permutation.
    from .mc4_no_title import MODE as NO_TITLE, OPTIONS_FROM
    if mode == NO_TITLE:
        mode = OPTIONS_FROM
    rnd = random.Random(f"{seed}-{paper_id}-{mode}-{k}")
    while True:
        rnd.shuffle(order)
        if order.index(correct_index) != correct_index:
            return order


# ── reading the answer ───────────────────────────────────────────────────────

def parse_choice(text: str | None) -> str | None:
    """The chosen letter in a text answer (same as the old team's run.py).

    First character if it is A-D, else the first standalone A-D in the text,
    else None (counted as wrong, not dropped).
    """
    if not text:
        return None
    stripped = text.strip()
    if stripped and stripped[0].upper() in LETTERS4:
        return stripped[0].upper()
    found = _LETTER.findall(stripped.upper())
    return found[0] if found else None


def probs_from_logprobs(letter_logprobs: dict | None, letters=LETTERS4) -> dict | None:
    """Turn first-token logprobs ({token: logprob}) into probabilities over
    the letters, renormalised over the four letters only.

    Tokens are matched after stripping spaces (so ``"A"`` and ``" A"`` both
    count for A). A letter outside the provider's top-k gets 0. Returns None
    if no letter token is present.
    """
    if not letter_logprobs:
        return None
    mass = {L: 0.0 for L in letters}
    for tok, lp in letter_logprobs.items():
        key = str(tok).strip().upper()
        if key in mass:
            mass[key] += math.exp(float(lp))
    total = sum(mass.values())
    if total <= 0:
        return None
    return {L: v / total for L, v in mass.items()}
