"""Question ``lists`` (gen_select/docs/designdoc.md, Step 3b): the paper's distinct author lists of a Step 2 run, all
of them, numbered; the model chooses ONE by writing its number.

- Options (setting ``options``): ``all`` = every distinct list of the paper, in list_id order (the order first written
  in the answers: no ranking rule decides what the model sees; ``rule`` must then be null); or an integer k >= 2 = the
  top k lists of the ranking rule ``rule`` (group/rankings/), in that rule's order, for a later run that compares the
  full candidate set with a cut one (user, 2026-11-01: the configs use ``all`` for now).
- Shown text: each list's ``shown_text`` as Step 2 wrote it (an answer the model ended itself), not reformatted.
- Asked when the paper has 2 or more options; one option: no question, it is the pick (as select/picks.py); none
  (every answer named nobody): no question, no pick.
- Parse: the first integer of the answer that is in 1..n (as the prior work reads the first letter of an answer); none
  in range: unparsed (null). Integers outside 1..n are kept apart (numbered.split_numbers). Example, n = 30: "12" ->
  [12]; "0, 31, 4" -> [4], out of range [0, 31]; "List 12 is correct" -> [12]; "I cannot tell" -> null.
- Pick: the list chosen by more than half of the orders asked (numbered.tally); else no pick, recorded as
  ``no_majority``. Example, 3 orders choosing lists 5, 5, 9: list 5 (2 of 3); 5, 9, 2: no majority.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import ConfigError

from ...group.rankings import RANKINGS
from ..numbered import split_numbers

NAME = "lists"
PROMPT_FILE = Path(__file__).resolve().parents[4] / "config" / "prompts" / "mc_choose_lists.txt"
MIN_ASKED = 2                                           # one list is its own pick, as in select/picks.py


def check_options(options, rule, where: str) -> None:
    """``options`` ``all`` with ``rule`` null, or an integer k >= 2 with ``rule`` one of group/rankings."""
    if options == "all":
        if rule is not None:
            raise ConfigError(f"{where}: options all shows every list in list_id order; rule must be null, got {rule!r}")
        return
    if isinstance(options, bool) or not isinstance(options, int) or options < MIN_ASKED:
        raise ConfigError(f"{where}: options must be 'all' or an integer of at least {MIN_ASKED}, got {options!r}")
    if rule not in RANKINGS:
        raise ConfigError(f"{where}: options {options} takes the top lists of a rule of {sorted(RANKINGS)}, got {rule!r}")


def n_candidates(line: dict) -> int:
    """The paper's distinct lists in the Step 2 line."""
    return len(line["lists"])


def options_of(line: dict, options, rule) -> list[dict]:
    """The options of one paper, ``{"id": list_id, "text": shown_text}``, in the base order (module docstring)."""
    by_id = {lst["list_id"]: lst for lst in line["lists"]}
    ids = sorted(by_id) if options == "all" else line["ranks"][rule][:options]
    return [{"id": i, "text": by_id[i]["shown_text"]} for i in ids]


def parse(text: str | None, n: int) -> tuple[list[int] | None, list[int]]:
    """``([number], out_of_range)`` with the first integer in 1..n, or ``(None, out_of_range)`` when there is none."""
    inside, outside = split_numbers(text, n)
    return (inside[:1] or None), outside


def pick(option_ids: list, majority: list) -> tuple:
    """``(pick, pick_by)`` of an asked paper: the one list chosen by more than half of the orders, else no pick."""
    return (majority[0], "majority") if majority else (None, "no_majority")


def unasked(option_ids: list) -> tuple:
    """``(pick, pick_by)`` of a paper not asked: its one list, or none."""
    return (option_ids[0], "only_option") if option_ids else (None, "no_options")
