"""Question types, one file each: how the question is written and how its answer is read
(open.py, mc4.py, mc4_no_title.py, mc2.py). Prompt texts stay in config/prompts/."""

from __future__ import annotations

from .mc4 import mc4_text
from .mc4_no_title import MODE as NO_TITLE
from .mc4_no_title import mc4_text_no_title


def mc_question_text(mode: str, paper: dict, options: list[list[str]]) -> str:
    """The 4-option question for one MC mode (the no-title control hides the title)."""
    if mode == NO_TITLE:
        return mc4_text_no_title(paper["field"], paper["year"], options)
    return mc4_text(paper["title"], paper["year"], options)
