"""Question ``names`` (gen_select/docs/designdoc.md, Step 3b): every distinct person of the paper's answers in a Step 2
run, numbered; the prompt asks the model to choose EVERY name it thinks is an author, or "none". The answer is
recorded as written and not read here (user, 2026-10-31: reading it belongs to Step 4).

- Options (setting ``options``): ``all`` only, with ``rule`` null: every person of the Step 2 line (PERSON_FIELDS),
  each shown ONCE by ``name``, the person's first spelling (the one every later spelling was matched against), so a
  person written "Alexander Teplov" and "A. Teplov" is one option, not two; on one line with single spaces
  (numbered.one_line; user, 2026-11-01: no line breaks, no extra spaces). No ranking of people is designed, so a top
  k is refused rather than guessed. The pipeline shuffles the people with the run's seed (numbered.shuffled).
- Asked whenever the paper has at least 1 person (one person is still a yes-or-no question: is this name an author?);
  a paper with no person (every answer named nobody) is not asked and gets no row.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import ConfigError

from ..numbered import one_line

NAME = "names"
PROMPT_FILE = Path(__file__).resolve().parents[4] / "config" / "prompts" / "mc_choose_names.txt"
MIN_ASKED = 1


def check_options(options, rule, where: str) -> None:
    """``options`` must be ``all`` and ``rule`` null (module docstring)."""
    if options != "all" or rule is not None:
        raise ConfigError(f"{where}: the names question shows every person: options all and rule null, got "
                          f"options {options!r}, rule {rule!r}")


def options_of(line: dict, options, rule) -> list[dict]:
    """The options of one paper, ``{"id": person, "text": name}``, in person order; the pipeline shuffles them."""
    return [{"id": p["person"], "text": one_line(p["name"])} for p in sorted(line["people"], key=lambda p: p["person"])]
