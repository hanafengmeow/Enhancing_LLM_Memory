"""The texts of one pair and what is noted about them: x as the model saw it, each side in its two writings (as given,
and every name 'initial. surname'), the name style of a side, the repeated names (the model's own, and the ones the
rewriting makes), token counts.

A name style (``style``): ``initials`` when every name's first name is an initial ("H. Ahn"), ``full`` when every
first name is written out ("Heping Zhang"), ``mixed`` when both occur, ``none`` when there are no names. The dataset
writes most true lists with initials and the model most answers with full names (3,446 build papers of split v3:
the two sides differ in style in 2,687, 78%), so the style is noted per side and the two writings are both kept: the
difference of states on the given texts holds a format part, the one on the rewritten texts does not, and the
rewritten y- is no longer what the model wrote. Nothing here decides which one a later step uses.
"""

from __future__ import annotations

from shared_core.authorship.names import SEPARATOR, has_full_first_name, initial_surnames
from shared_core.prompt import open_prompt

from .results import FULL, INITIALS, MIXED, NONE


def joined(names: list[str]) -> str:
    """The names as answer text, in order and uncapped: "H. Ahn; Wei-Yin Loh"."""
    return SEPARATOR.join(names)


def rewritten(names: list[str]) -> str:
    """Every name 'initial. surname' (shared_core.authorship.names.initial_surnames: "Heping Zhang" -> "H. Zhang",
    "J. W. H. van Ommen" -> "J. van Ommen", "P S Aleksandrov" -> "P. Aleksandrov", a name already so unchanged),
    joined: "H. Ahn; W. Loh". Empty for no names."""
    return joined(initial_surnames(names))


def style(names: list[str]) -> str:
    """initials / full / mixed / none (module docstring), by shared_core.authorship.names.has_full_first_name per
    name: "Wei-Yin Loh" is full, "H. Ahn" is an initial, a one-word name counts as an initial (no first name)."""
    if not names:
        return NONE
    full = sum(has_full_first_name(n) for n in names)
    return FULL if full == len(names) else INITIALS if full == 0 else MIXED


def duplicates(names: list[str]) -> int:
    """How many names repeat an earlier one: ["W. Zhang", "W. Zhang", "D. Thomas"] -> 1."""
    return len(names) - len(set(names))


def n_tokens(tokenizer, text: str) -> int:
    """The tokens of a text alone (no special tokens added: x_text already holds its template's)."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def pair_texts(tokenizer, paper: dict, row: dict) -> dict:
    """The text columns of a pair from a paper (title, year, authors) and its Step 1 open row (generated_text, names):
    x_text, authors, y_plus, y_plus_rewritten, y_plus_style, y_minus, y_minus_names, y_minus_rewritten,
    y_minus_style, n_dup_y_minus (the model's own exact repeats), n_dup_rewriting (the repeats the rewriting adds),
    styles_differ, same_text and the five token counts."""
    authors, names = list(paper["authors"]), list(row["names"])
    x = open_prompt(tokenizer, paper["title"], paper["year"])
    y_plus, y_plus_rw = joined(authors), rewritten(authors)
    y_minus, y_minus_rw = row["generated_text"], rewritten(names)
    plus_style, minus_style = style(authors), style(names)
    return {
        "x_text": x, "authors": authors, "y_plus": y_plus, "y_plus_rewritten": y_plus_rw, "y_plus_style": plus_style,
        "y_minus": y_minus, "y_minus_names": names, "y_minus_rewritten": y_minus_rw, "y_minus_style": minus_style,
        "n_dup_y_minus": duplicates(names), "n_dup_rewriting": duplicates(initial_surnames(names)) - duplicates(names),
        "styles_differ": int(plus_style != minus_style), "same_text": int(y_plus == y_minus),
        "n_tokens_x": n_tokens(tokenizer, x), "n_tokens_y_plus": n_tokens(tokenizer, y_plus),
        "n_tokens_y_plus_rewritten": n_tokens(tokenizer, y_plus_rw), "n_tokens_y_minus": n_tokens(tokenizer, y_minus),
        "n_tokens_y_minus_rewritten": n_tokens(tokenizer, y_minus_rw),
    }
