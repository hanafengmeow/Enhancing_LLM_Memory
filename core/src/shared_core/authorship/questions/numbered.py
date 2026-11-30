"""A numbered question over a paper's own candidates (gen_select/docs/designdoc.md, Step 3b; starts_choice's answer
step): the numbered options, the seeded base order of a paper's options, its rotations and the question text. The
experiment decides which options it shows and which prompt file it names. Nothing here reads an answer: the steps
record the raw answers only (user, 2026-10-31). Moved here unchanged from gen_select/src/gen_select/choose/numbered.py
on 2026-11-30, when starts_choice became its second user; the counts below are gen-select's.

- Labels are numbers 1..n, "1: <text>" one per line (user, 2026-10-31): a paper has up to 30 lists and up to 329
  people (Step 2 run t07-p08-k20-first30, counted 2026-10-31), more than 26 letters.
- Base order: a seeded random permutation of the paper's options (user, 2026-10-31). Each option gets the key
  sha256("<seed>|<paper id>|<option id>") and the options are sorted by it, so the order depends only on the seed,
  the paper and the option ids (hashlib, never Python's hash(), which changes between processes, nor the random
  module), every paper gets its own order, and a resumed or repeated run builds the same one. Why: in the order first
  written (list_id order) the list the model wrote most often stood first in 21.4% of the 3,297 papers with one most
  frequent list (Step 2 run t07-p08-k20-first30; chance 1/n: 6.5%; code-review P2, recounted 2026-10-31), so a
  preference for number 1 would have looked like a preference for the frequent list; in the seeded order (seed 42)
  it stands first in 6.9%.
  What it gives up: nothing recorded is lost, since every row keeps the option ids at numbers 1..n (``shown``).
- Orders: the base order rotated by the shifts (j * n) // n_orders, j = 0 .. n_orders - 1, distinct shifts only
  (user, 2026-10-31: 3 orders, not every rotation, since n rotations of 30 lists, or of 329 names, would cost n
  questions a paper). Shift s shows base option (i + s) mod n at number i + 1. Example, n = 30: shifts 0, 10, 20, so
  base option 0 stands at numbers 1, 21, 11; n = 2: shifts 0, 0, 1, so 2 orders; n = 1: 1 order. What the rotations
  do and do not do: each option stands once in each third of the numbers, but the rotations move whole thirds, so
  within a third the options keep their base order and their neighbours; a preference for one position (number 1,
  say) is therefore not averaged out, only spread over 3 options per paper. The seeded base order is what breaks the
  link between that position and how often the model wrote an option; the position effect itself stays for Step 4
  to measure from ``shown``.
- One option, one line (user, 2026-11-01: "1: the complete list", "name, name", no line breaks, no extra spaces):
  every name is written on one line with single spaces (``one_line``: its whitespace runs, line breaks included,
  become one space; leading and trailing space removed) and without a final full stop (user, 2026-11-01: the scores'
  splitter leaves the answer's closing "." on its last name, "Carlos Sáinz."; the final dots are removed ("S. N. .." -> "S. N"), the
  dots of initials inside a name stay; a "name" of dots only, the splitter's junk (9 at T=1.0), is shown as written; on the configs' Step 2 runs it touched 2,240 / 14,141 list options and 1,622 / 13,030
  name options at T=0.7 / T=1.0, code-review's count; a name ending in an initial or "Jr." loses that dot too) and a list is its names joined by ", " (``NAME_JOIN``).
  Why: the model's own texts carry line breaks and words around the names (on Step 2 run t10-nocut-first50, 2,348
  lists' shown_text hold a line break, 11 of them their own "1." lines; names with a line break in 471 papers), which
  broke the one-option-per-line layout. What it gives up: the model's own separators and any words around the names
  (the names themselves are unchanged); a name that holds a comma ("William A. Ricci, Jr.": 64 lists at T=0.7, 285 at
  T=1.0) reads as two names in a list option.
- The question text: the experiment's prompt file (``prompt``, one of the question type's PROMPTS) with {title},
  {year}, {options} and {n} (the number of options; mc_choose_lists_v2.txt uses it), sent as one user message in
  the model's chat template (shared_core: mc_messages, render_chat; thinking as in models.yaml), as every
  multiple-choice question of this project.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from shared_core.authorship.questions.mc4 import mc_messages
from shared_core.llm.chat import render_chat


NAME_JOIN = ", "                       # between the names of a list option


def one_line(name: str) -> str:
    """``name`` on one line with single spaces and without a final full stop (module docstring): "Sharon L. Tan
    \nChen" -> "Sharon L. Tan Chen"; "Carlos Sáinz." -> "Carlos Sáinz"; "..." stays "..."."""
    text = " ".join(name.split())
    return text.rstrip(". ") or text          # a "name" of dots only (the splitter's junk) is shown as written


def shuffled(options: list[dict], seed: int, paper_id: str) -> list[dict]:
    """``options`` (each with an ``id``) in the paper's seeded base order: sorted by sha256 of seed, paper id and option
    id (module docstring); a complete permutation of the input, the same for the same seed and paper."""
    def key(o: dict) -> str:
        return hashlib.sha256(f"{seed}|{paper_id}|{o['id']}".encode("utf-8")).hexdigest()
    return sorted(options, key=key)


def shifts(n: int, n_orders: int) -> list[int]:
    """The distinct shifts (j * n) // n_orders, j = 0 .. n_orders - 1, in that order (module docstring)."""
    out: list[int] = []
    for j in range(n_orders):
        s = (j * n) // n_orders
        if s not in out:
            out.append(s)
    return out


def rotated(items: list, shift: int) -> list:
    """``items`` in the order of ``shift``: position i holds base item (i + shift) mod n."""
    n = len(items)
    return [items[(i + shift) % n] for i in range(n)]


def numbered_options(texts: list[str]) -> str:
    """The options as the question shows them: "1: <text>", one per line, in the order given."""
    return "\n".join(f"{i}: {text}" for i, text in enumerate(texts, 1))


def question_text(prompt_file: Path, title: str, year, texts: list[str]) -> str:
    """The question of ``prompt_file`` for options ``texts`` in the order shown (number 1 first); ``{n}`` in the
    prompt is the number of options (mc_choose_lists_v2.txt: "a number from 1 to {n}"; a prompt without it is
    unchanged)."""
    return prompt_file.read_text(encoding="utf-8").format(title=title, year=year, options=numbered_options(texts),
                                                          n=len(texts))


def question_prompt(tokenizer, prompt_file: Path, title: str, year, texts: list[str]) -> str:
    """The question in the model's chat template, ending where the answer begins."""
    return render_chat(tokenizer, mc_messages(question_text(prompt_file, title, year, texts)))
