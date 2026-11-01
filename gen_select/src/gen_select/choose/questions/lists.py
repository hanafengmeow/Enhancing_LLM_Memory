"""Question ``lists`` (gen_select/docs/designdoc.md, Step 3b): the paper's distinct author lists of a Step 2 run, all
of them, numbered; the prompt asks the model to choose ONE by writing its number. The answer is recorded as written
and not read here (user, 2026-10-31: reading it belongs to Step 4).

- Options (setting ``options``): ``all`` = every distinct list of the paper (``rule`` must then be null: no ranking
  rule decides what the model sees); or an integer k >= 2 = the top k lists of the ranking rule ``rule``
  (group/rankings/), for a later run that compares the full candidate set with a cut one (user, 2026-10-31: the
  configs use ``all`` for now, the top-k variant is kept). Either way the pipeline then shuffles the options with the
  run's seed (numbered.shuffled), so the order the model sees is neither the order first written nor the rule's.
- Shown text: each list's ``shown_text`` as Step 2 wrote it (an answer the model ended itself), not reformatted.
- Asked when the paper has 2 or more options; a paper with one list or none is not asked and gets no row (a question
  with one option has only one answer to give).
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import ConfigError

from ...group.rankings import RANKINGS

NAME = "lists"
PROMPT_FILE = Path(__file__).resolve().parents[4] / "config" / "prompts" / "mc_choose_lists.txt"
MIN_ASKED = 2                                           # one list leaves nothing to choose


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


def options_of(line: dict, options, rule) -> list[dict]:
    """The options of one paper, ``{"id": list_id, "text": shown_text}``: every list (list_id order) or the top k of
    ``rule`` (the rule's order); the pipeline shuffles them before they are shown."""
    by_id = {lst["list_id"]: lst for lst in line["lists"]}
    ids = sorted(by_id) if options == "all" else line["ranks"][rule][:options]
    return [{"id": i, "text": by_id[i]["shown_text"]} for i in ids]
