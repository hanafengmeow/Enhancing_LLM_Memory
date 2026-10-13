"""The no-title control: exactly the random_field question (same options, same order, same correct
letter, same shuffles), but the question does not show the title -- only the field and the year
(config/prompts/mc_no_title.txt). A model that still picks the right list is reading surface cues in
the options, not its memory of the paper.
"""

from __future__ import annotations

from ...common.config import read_prompt
from ..distractors import RANDOM_FIELD
from .mc4 import join_names

MODE = "no_title"
OPTIONS_FROM = RANDOM_FIELD          # the items and the shuffles are those of this mode
PROMPT_FILE = "mc_no_title.txt"


def mc4_text_no_title(field: str, year, options: list[list[str]]) -> str:
    """4-option question that does NOT show the title (control mode ``no_title``).

    The model only sees the field, the year and the four author lists. If it
    still picks the right list, it is not using memory of the paper.
    """
    assert len(options) == 4
    return read_prompt(PROMPT_FILE).format(
        field=field, year=year,
        option_a=join_names(options[0]), option_b=join_names(options[1]),
        option_c=join_names(options[2]), option_d=join_names(options[3]),
    )


def build_no_title_items(random_field_records: list[dict]) -> list[dict]:
    """The ``no_title`` items: the SAME options, order and correct letter as
    the random_field items. Nothing new is sampled; only ``mode`` changes."""
    return [{**r, "options": [list(o) for o in r["options"]], "mode": MODE}
            for r in random_field_records]
