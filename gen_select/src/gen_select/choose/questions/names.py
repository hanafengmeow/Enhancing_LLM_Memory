"""Question ``names`` (gen_select/docs/designdoc.md, Step 3b): every distinct person of the paper's answers in a Step 2
run, numbered; the model chooses EVERY name it thinks is an author, or none.

- Options (setting ``options``): ``all`` only, with ``rule`` null: every person of the Step 2 line (PERSON_FIELDS), in
  person order (the order first written), shown by ``name``, the person's first spelling (the one every later spelling
  was matched against). No ranking of people is designed, so a top k is refused rather than guessed.
- Asked whenever the paper has at least 1 person (one person is still a yes-or-no question: is this name an author?);
  no person (every answer named nobody): no question, no pick.
- Parse, in this order: an answer whose first word is "none" (any case: "none", "None.", "NONE of them") is the empty
  set, whatever follows (the model's first word is its answer, as the lists question reads the first number); else
  every integer in 1..n, deduplicated, in the order written; an answer with neither is unparsed (null). Integers
  outside 1..n are kept apart (numbered.split_numbers). Example, n = 5: "2, 4" -> [2, 4]; "3, 3" -> [3]; "4, 9, 1"
  -> [4, 1], out of range [9]; "None" -> []; "" -> null; "Smith" -> null.
- Pick: the people chosen by more than half of the orders asked (numbered.tally); it may be empty. Example, 3 orders
  choosing {1, 4}, {4}, {2, 4} of persons 1, 2, 4: person 4 (3 of 3); 1 and 2 have 1 vote each, not picked.
"""

from __future__ import annotations

import re
from pathlib import Path

from shared_core.common.config import ConfigError

from ..numbered import split_numbers

NAME = "names"
PROMPT_FILE = Path(__file__).resolve().parents[4] / "config" / "prompts" / "mc_choose_names.txt"
MIN_ASKED = 1
NONE_WORD = "none"
FIRST_WORD = re.compile(r"\s*([A-Za-z]+)")


def check_options(options, rule, where: str) -> None:
    """``options`` must be ``all`` and ``rule`` null (module docstring)."""
    if options != "all" or rule is not None:
        raise ConfigError(f"{where}: the names question shows every person: options all and rule null, got "
                          f"options {options!r}, rule {rule!r}")


def n_candidates(line: dict) -> int:
    """The paper's distinct people in the Step 2 line."""
    return len(line["people"])


def options_of(line: dict, options, rule) -> list[dict]:
    """The options of one paper, ``{"id": person, "text": name}``, in person order."""
    return [{"id": p["person"], "text": p["name"]} for p in sorted(line["people"], key=lambda p: p["person"])]


def parse(text: str | None, n: int) -> tuple[list[int] | None, list[int]]:
    """``(numbers, out_of_range)``: [] for "none", the in-range numbers, or None when the answer has neither."""
    inside, outside = split_numbers(text, n)
    first = FIRST_WORD.match(text or "")
    if first and first.group(1).lower() == NONE_WORD:
        return [], outside
    return (inside or None), outside


def pick(option_ids: list, majority: list) -> tuple:
    """``(pick, pick_by)`` of an asked paper: the people chosen by more than half of the orders (maybe none)."""
    return list(majority), "majority"


def unasked(option_ids: list) -> tuple:
    """``(pick, pick_by)`` of a paper not asked: it has no person, so no pick."""
    if option_ids:
        raise ValueError("a paper with a person is always asked the names question")
    return None, "no_options"
