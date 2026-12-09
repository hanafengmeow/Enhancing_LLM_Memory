"""The two scores of one reply against a question's gold strings (docs/designdoc.md, evaluate).

    main     Mallen et al.'s rule as their code has it (dataset_facts.md section 12): the reply's first line after a
             leading blank line is dropped; correct when some gold string is in it as written, in lower case or
             capitalised.
    strict   the reply's first answer only (the text before the first ";" or line break, a leading "A:" taken off);
             a refusal or "none" is wrong; a gold string of 3 characters or fewer counts only
             when it is the whole first answer (compared case-insensitively, punctuation and spaces around trimmed);
             any longer gold string counts when it occurs in the first answer with no letter or digit right before or
             after it, in any case; a gold string ending in a full stop also counts when the whole first answer is
             it without that stop ("polit." against "polit": the judge drops a final full stop), never inside a
             longer answer ("U.S." does not match "U.S.S.R.", "Can." does not match "it can vary").

Gold strings are cleaned first: invisible format characters removed (zero-width and direction marks), white space
collapsed, empty strings left out (26 WITQA rows hold one, which would accept any reply).

Example: gold ["Vienna", "Wien"]; "Charles Pergler was born in Vienna, Austria." is correct on main (it contains
"Vienna") and on strict (the whole word in the first answer); "Viennese" is wrong on both. Gold ["IN", "India"]: "It is
in Pakistan." is correct on main (its lower-case form "in" is in the reply) and wrong on strict ("IN" is not the whole
answer, "India" is not there)."""

from __future__ import annotations

import re
import unicodedata

from ..common.normal import normal_form
from ..judge.rules import NO_ANSWER, PREFIX, label

SHORT = 3
TRIM = " \t\n.,;:!?\"'()[]*"


def clean_golds(golds: list[str]) -> list[str]:
    out = []
    for g in golds:
        g = "".join(ch for ch in g if unicodedata.category(ch) != "Cf")
        g = " ".join(g.split())
        if g and g not in out:
            out.append(g)
    return out


def first_line(reply: str) -> str:
    """Mallen's prediction: the reply without a leading blank line, up to its first line break."""
    r = reply[2:] if reply.startswith("\n\n") else reply
    return r.split("\n")[0]


def main_correct(reply: str, golds: list[str]) -> bool:
    pred = first_line(reply)
    return any(g in pred or g.lower() in pred or g.capitalize() in pred for g in clean_golds(golds))


def first_answer(reply: str) -> str:
    """The text before the first ";" or line break, without a leading "A:" (a final full stop stays: "Warner Bros."
    must still match; a full stop after a word is no letter or digit, so "Paris." matches "Paris")."""
    return PREFIX.sub("", reply.strip()).split("\n")[0].split(";")[0].strip()


def is_refusal(reply: str) -> bool:
    return normal_form(reply) == "none" or label(reply)[0] == NO_ANSWER


def strict_correct(reply: str, golds: list[str]) -> bool:
    if is_refusal(reply):
        return False
    a = first_answer(reply)
    for g in clean_golds(golds):
        if len(g) <= SHORT:
            if a.strip(TRIM).casefold() == g.strip(TRIM).casefold():
                return True
        elif re.search(r"(?<![^\W_])" + re.escape(g) + r"(?![^\W_])", a, re.IGNORECASE):
            return True
        elif g.endswith(".") and a.strip(TRIM).casefold() == g.rstrip(".").rstrip().casefold() != "":
            return True                       # "polit." against a whole answer "polit" (the judge drops a final stop)
    return False
