"""The multiple-choice question of Step 3 (gen_select/docs/designdoc.md, Step 3): its options, its orders, its text and
how a letter is read from a generated answer.

- Options: the top ``n`` lists of one ranking rule of a Step 2 line (fewer when the paper has fewer lists), each shown
  as the model wrote it (its ``shown_text``), not reformatted (the user, 2026-10-28).
- Orders: ``m`` options are asked in ``m`` orders, order ``k`` showing option ``(i + k) mod m`` at letter ``i``
  (rotations), so each option stands once at each letter and a preference for a letter is averaged out. Example,
  3 options x, y, z: order 0 = x y z, order 1 = y z x, order 2 = z x y.
- Text: gen_select/config/prompts/mc_select.txt, the prior work's recognition prompt (core/config/prompts/
  mc_recognition.txt) with three changes (the user, 2026-10-28): no number of options, no "Exactly one is correct"
  (the options are the model's own lists, all may be wrong), and the task "choose one author list, the one most
  likely to be correct"; its two examples unchanged. The options are listed "A: <text>", one per line, A, B, C, ...
  The question is one user message in the model's chat template (thinking as in models.yaml), as every
  multiple-choice question of the steering experiment.
- A generated answer's letter: its first character when that is one of the question's letters, else the first
  letter of the question standing alone in the text, else None (the prior work's parse_choice, for any number of
  letters).
"""

from __future__ import annotations

import re
from pathlib import Path

from shared_core.authorship.questions.mc4 import mc_messages
from shared_core.llm.chat import render_chat

LETTERS = "ABCDEFGH"                               # at most 8 options (the designdoc: 4 and 8)
PROMPT_FILE = Path(__file__).resolve().parents[3] / "config" / "prompts" / "mc_select.txt"


def options_of(line: dict, rule: str, n: int) -> list[dict]:
    """The options of one paper: ``{"list_id", "shown_text"}`` of the top ``n`` lists in the order of ``rule``."""
    by_id = {lst["list_id"]: lst for lst in line["lists"]}
    return [{"list_id": i, "shown_text": by_id[i]["shown_text"]} for i in line["ranks"][rule][:n]]


def orders(m: int) -> list[list[int]]:
    """The ``m`` orders of ``m`` options: order ``k`` lists the option indices shown at A, B, ... (module docstring)."""
    return [[(i + k) % m for i in range(m)] for k in range(m)]


def question_text(title: str, year, texts: list[str]) -> str:
    """The question for options ``texts``, in the order shown (A first)."""
    if not 1 <= len(texts) <= len(LETTERS):
        raise ValueError(f"{len(texts)} options; a question has 1 to {len(LETTERS)}")
    options = "\n".join(f"{letter}: {text}" for letter, text in zip(LETTERS, texts))
    return PROMPT_FILE.read_text(encoding="utf-8").format(title=title, year=year, options=options)


def question_prompt(tokenizer, title: str, year, texts: list[str]) -> str:
    """The question in the model's chat template, ending where the answer begins."""
    return render_chat(tokenizer, mc_messages(question_text(title, year, texts)))


def parse_letter(text: str | None, letters: str) -> str | None:
    """The letter of a generated answer among ``letters`` (module docstring); None when there is none."""
    if not text or not text.strip():
        return None
    stripped = text.strip()
    if stripped[0].upper() in letters:
        return stripped[0].upper()
    found = re.findall(rf"\b([{letters}])\b", stripped.upper())
    return found[0] if found else None
