"""Question ``lists`` (gen_select/docs/designdoc.md, Step 3b): the paper's distinct author lists of a Step 2 run, all
of them, numbered; the prompt asks the model to choose ONE by writing its number. The answer is recorded as written
and not read here (user, 2026-10-31: reading it belongs to Step 4).

- Options (setting ``options``): ``all`` = every distinct list of the paper (``rule`` must then be null: no ranking
  rule decides what the model sees); or an integer k >= 2 = the top k lists of the ranking rule ``rule``
  (group/rankings/), for a later run that compares the full candidate set with a cut one (user, 2026-10-31: the
  configs use ``all`` for now, the top-k variant is kept). Either way the pipeline then shuffles the options with the
  run's seed (numbered.shuffled), so the order the model sees is neither the order first written nor the rule's.
- Shown text (user, 2026-11-01): the list's names only, each on one line, joined by ", " (numbered.one_line,
  NAME_JOIN), so one option is one complete list on one line. The names are those Step 2 grouped the list by: its
  ``shown_text`` split as the scores split an answer (shared_core panel.answer_names, an answer that stopped), or,
  when Step 2 showed the names of a list whose answers were all cut (``shown_text`` = those names joined by
  group.results.SHOWN_JOIN), that text split at SHOWN_JOIN; the number of names is checked against the list's people
  (not each name: 9 of 436,527 lists of t10-nocut-first50, all-cut garbage answers, re-split to the right count with
  a closing quote dropped; Step 4 reads list ids, not this text), and a list where neither split gives it is refused
  (it can only happen if the scores' splitter changes after Step 2) (none on the two Step 2 runs of the configs: 3 of
  436,527 lists of t10-nocut-first50 take the second way, counted 2026-11-01). Example: shown_text "The authors
  are:\n\nJosé Luis Reynoso; Carlos Sáinz." -> "José Luis Reynoso, Carlos Sáinz" (the names as the scores split them, the final full stop removed).
- Asked when the paper has 2 or more options; a paper with one list or none is not asked and gets no row (a question
  with one option has only one answer to give).
"""

from __future__ import annotations

from shared_core.authorship.lists import option_text
from shared_core.authorship.metrics.panel import answer_names
from shared_core.common.config import ConfigError

from ...group.rankings import RANKINGS
from ...group.results import RANKED_LISTS, SHOWN_JOIN

NAME = "lists"
PROMPTS = ("mc_choose_lists.txt",                    # the first prompt: examples answer 1 and 2, no range said
           "mc_choose_lists_v2.txt")                  # examples answer 3 and 4; "a number from 1 to {n}" (user, 2026-11-25)
MIN_ASKED = 2                                           # one list leaves nothing to choose
RANKED = RANKED_LISTS                                   # ``rule`` is a rule of the lists (group/rankings/)


def check_options(options, rule, where: str) -> None:
    """``options`` ``all`` with ``rule`` null, or an integer k >= 2 with ``rule`` one of group/rankings."""
    if options == "all":
        if rule is not None:
            raise ConfigError(f"{where}: options all shows every list; rule must be null, got {rule!r}")
        return
    if isinstance(options, bool) or not isinstance(options, int) or options < MIN_ASKED:
        raise ConfigError(f"{where}: options must be 'all' or an integer of at least {MIN_ASKED}, got {options!r}")
    if rule not in RANKINGS:
        raise ConfigError(f"{where}: options {options} takes the top lists of a rule of {sorted(RANKINGS)}, got {rule!r}")


def list_names(lst: dict) -> list[str]:
    """The names of one Step 2 list, in the order written (module docstring)."""
    names = answer_names(lst["shown_text"], "stop")
    if len(names) != len(lst["people"]):
        names = lst["shown_text"].split(SHOWN_JOIN)
    if len(names) != len(lst["people"]):
        raise ValueError(f"list {lst['list_id']}: its shown_text gives {len(names)} names, the list has "
                         f"{len(lst['people'])} people")
    return names


def list_text(lst: dict) -> str:
    """The option text of one list: its names on one line joined by ", " (shared_core.authorship.lists.option_text)."""
    return option_text(list_names(lst))


def options_of(line: dict, options, rule) -> list[dict]:
    """The options of one paper, ``{"id": list_id, "text": list_text}``: every list (list_id order) or the top k of
    ``rule`` (the rule's order); the pipeline shuffles them before they are shown."""
    by_id = {lst["list_id"]: lst for lst in line["lists"]}
    ids = sorted(by_id) if options == "all" else line["ranks"][rule][:options]
    return [{"id": i, "text": list_text(by_id[i])} for i in ids]
