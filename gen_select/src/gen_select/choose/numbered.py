"""What the two questions of the choose step share (gen_select/docs/designdoc.md, Step 3b): numbered options, their
orders, the numbers read from a generated answer and the votes of a paper's orders. A question type (questions/)
decides which options it shows, how many numbers an answer may give and what the votes make its pick.

- Labels are numbers 1..n, "1: <text>" one per line (user, 2026-11-01): a paper has up to about 30 lists and up to
  329 people (Step 2 run t07-p08-k20-first30), more than 26 letters.
- Orders: the base order rotated by the shifts (j * n) // n_orders, j = 0 .. n_orders - 1, distinct shifts only (user,
  2026-11-01: 3 orders, not every rotation, since n rotations of 30 lists, or of 329 names, would cost n questions a
  paper). Shift s shows base option (i + s) mod n at number i + 1, so with 3 orders every option stands once early,
  once in the middle and once late, and a preference for a position is averaged out. Example, n = 30: shifts 0, 10,
  20 (base option 0 at numbers 1, 21, 11); n = 2: shifts 0, 0, 1, so 2 orders; n = 1: 1 order.
- Numbers in an answer: every run of digits, in order; the ones in 1..n are the answer's numbers (deduplicated, in
  order), the others are kept apart (out of range) and never read as a choice. Example, n = 5: "3, 7, 3, 0" gives
  [3] in range and [7, 0] out of range.
- Votes: per option, the orders whose parsed answer chose it; an unparsed order votes for nothing. The majority: the
  options chosen by more than half of the orders asked (unparsed orders count among the orders asked, so an answer
  the model did not give in a readable form never helps an option win). Votes are stored, so Step 4 can use another
  threshold without a new GPU run.
- The question text: the question type's prompt file with {title}, {year} and {options}, sent as one user message in
  the model's chat template (shared_core: mc_messages, render_chat; thinking as in models.yaml), as every
  multiple-choice question of this project.
"""

from __future__ import annotations

import re
from pathlib import Path

from shared_core.authorship.questions.mc4 import mc_messages
from shared_core.llm.chat import render_chat

DIGITS = re.compile(r"\d+")


def shifts(n: int, n_orders: int) -> list[int]:
    """The distinct shifts (j * n) // n_orders, j = 0 .. n_orders - 1, in that order (module docstring)."""
    if n < 1 or n_orders < 1:
        raise ValueError(f"shifts of {n} options in {n_orders} orders: both must be at least 1")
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
    """The question of ``prompt_file`` for options ``texts`` in the order shown (number 1 first)."""
    return prompt_file.read_text(encoding="utf-8").format(title=title, year=year, options=numbered_options(texts))


def question_prompt(tokenizer, prompt_file: Path, title: str, year, texts: list[str]) -> str:
    """The question in the model's chat template, ending where the answer begins."""
    return render_chat(tokenizer, mc_messages(question_text(prompt_file, title, year, texts)))


def split_numbers(text: str | None, n: int) -> tuple[list[int], list[int]]:
    """``(in_range, out_of_range)``: the integers of ``text`` in 1..n and the others, each deduplicated, in the order
    written. Example, n = 5: "3, 7, 3, 0" gives ([3], [7, 0]); None or "" gives ([], [])."""
    inside: list[int] = []
    outside: list[int] = []
    for m in DIGITS.findall(text or ""):
        x = int(m)
        bucket = inside if 1 <= x <= n else outside
        if x not in bucket:
            bucket.append(x)
    return inside, outside


def tally(option_ids: list, rows: list[dict], n_orders: int) -> tuple[list[int], list]:
    """``(votes, majority)`` of one paper: ``votes[i]`` the orders whose ``chosen`` holds ``option_ids[i]``; the
    majority the options with votes > n_orders / 2, in the base order. ``rows`` must be the paper's orders 0 ..
    n_orders - 1, once each (else ValueError: a vote count over missing or doubled orders would be wrong)."""
    if sorted(r["order"] for r in rows) != list(range(n_orders)):
        raise ValueError(f"orders {sorted(r['order'] for r in rows)} for {n_orders} orders planned")
    votes = {i: 0 for i in option_ids}
    for r in rows:
        for i in r["chosen"] or []:
            votes[i] += 1
    counts = [votes[i] for i in option_ids]
    return counts, [i for i, v in zip(option_ids, counts) if 2 * v > n_orders]
