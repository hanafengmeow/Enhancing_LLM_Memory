"""The 2-option multiple-choice question (ours, config/prompts/mc_2option.txt), used to build the MC
contrast vectors (stages/vectors/methods/mc_contrast.py). The text ends with 'Answer:'."""

from __future__ import annotations

from ...common.config import read_prompt
from .mc4 import join_names

LETTERS2 = ("A", "B")
PROMPT_FILE = "mc_2option.txt"


def mc2_text(title: str, year, option_a: list[str], option_b: list[str]) -> str:
    """2-option question text, ends with 'Answer:'."""
    return read_prompt(PROMPT_FILE).format(
        title=title, year=year,
        option_a=join_names(option_a), option_b=join_names(option_b),
    )
