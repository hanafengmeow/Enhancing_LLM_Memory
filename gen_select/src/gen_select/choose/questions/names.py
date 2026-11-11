"""Question ``names`` (gen_select/docs/designdoc.md, Step 3b): every distinct person of the paper's answers in a Step 2
run, numbered; the prompt asks the model to choose EVERY name it thinks is an author, or "none". The answer is
recorded as written and not read here (user, 2026-10-31: reading it belongs to Step 4).

- Options (setting ``options``): ``all`` with ``rule`` null = every person of the Step 2 line (PERSON_FIELDS); or an
  integer k >= 1 = the top k people of the people's rule ``rule`` (group/people_rankings/; user, 2026-11-11: with
  every person shown, a median 658 options at T=1.0, the model listed most of the numbers, so the next runs show the
  top 30 or 50; a paper with fewer people shows them all). Each person is shown ONCE by ``name``, the person's first
  spelling (the one every later spelling was matched against), so a person written "Alexander Teplov" and "A. Teplov"
  is one option, not two; on one line with single spaces (numbered.one_line; user, 2026-11-01: no line breaks, no
  extra spaces). Either way the pipeline shuffles the people with the run's seed (numbered.shuffled), so the order the
  model sees is not the rule's.
- Asked whenever the paper has at least 1 person (one person is still a yes-or-no question: is this name an author?);
  a paper with no person (every answer named nobody) is not asked and gets no row.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import ConfigError

from ...group.people_rankings import PEOPLE_RANKINGS
from ...group.results import RANKED_PEOPLE
from ..numbered import one_line

NAME = "names"
PROMPT_FILE = Path(__file__).resolve().parents[4] / "config" / "prompts" / "mc_choose_names.txt"
MIN_ASKED = 1
RANKED = RANKED_PEOPLE                                  # ``rule`` is a rule of the people (group/people_rankings/)


def check_options(options, rule, where: str) -> None:
    """``options`` ``all`` with ``rule`` null, or an integer k >= 1 with ``rule`` one of group/people_rankings."""
    if options == "all":
        if rule is not None:
            raise ConfigError(f"{where}: options all shows every person; rule must be null, got {rule!r}")
        return
    if isinstance(options, bool) or not isinstance(options, int) or options < MIN_ASKED:
        raise ConfigError(f"{where}: options must be 'all' or an integer of at least {MIN_ASKED}, got {options!r}")
    if rule not in PEOPLE_RANKINGS:
        raise ConfigError(f"{where}: options {options} takes the top people of a rule of {sorted(PEOPLE_RANKINGS)}, "
                          f"got {rule!r}")


def options_of(line: dict, options, rule) -> list[dict]:
    """The options of one paper, ``{"id": person, "text": name}``: every person (person order) or the top k of
    ``rule`` (the rule's order); the pipeline shuffles them before they are shown."""
    by_id = {p["person"]: p for p in line["people"]}
    ids = sorted(by_id) if options == "all" else line["people_ranks"][rule][:options]
    return [{"id": i, "text": one_line(by_id[i]["name"])} for i in ids]
