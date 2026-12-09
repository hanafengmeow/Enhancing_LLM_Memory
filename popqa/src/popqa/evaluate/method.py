"""What the method answers for one question text (docs/designdoc.md, choose and evaluate): per order of its choice
question, the option the written text names, read here (the choose step stores the text only).

    exact      the written text's normal form equals one option's
    contained  else, exactly one option occurs in it as whole words (common/normal.occurs_in), or several do and one
               of them holds all the others ("Veliko Tarnovo" holds the option "Tarnovo"): the fallback, recorded
    abstain    the text is "none" or a refusal (the model was told to write "none" when unsure)
    several    more than one option occurs in it and none holds all the others ("Rodgers; Hart")
    other      no option occurs in it (the model wrote an answer of its own)

The text is read without a leading "Answer:", the prompt's own last word, which the model repeats in about a third of
its replies (the smoke run choose/2026-12-09_qwen3-32b_starts-all.shard1of93: 281 of 804; "Answer: none" is abstain).

A text with 1 option was not asked: that option is the method's answer (how "single"); with none, the method has no
answer (how "no_options")."""

from __future__ import annotations

import re

from ..common.normal import normal_form, occurs_in
from .scoring import is_refusal

EXACT, CONTAINED, ABSTAIN, SEVERAL, OTHER, SINGLE, NO_OPTIONS = ("exact", "contained", "abstain", "several", "other",
                                                                 "single", "no_options")
NAMED = (EXACT, CONTAINED, SINGLE)          # the kinds whose answer is an option
ECHOED_LABEL = re.compile(r"^\s*answer\s*:\s*", re.I)


def named_option(written: str, options: list[dict]) -> tuple[str, dict | None]:
    """``(how, option or None)`` for one written choice text."""
    written = ECHOED_LABEL.sub("", written, count=1)
    w = normal_form(written)
    exact = [o for o in options if o["normal"] == w]
    if w and len(exact) == 1:
        return EXACT, exact[0]
    if is_refusal(written):
        return ABSTAIN, None
    found = [o for o in options if occurs_in(o["text"], written)]
    widest = [o for o in found if all(occurs_in(other["text"], o["text"]) for other in found)]
    if len(found) == 1 or len(widest) == 1:
        return CONTAINED, (found[0] if len(found) == 1 else widest[0])
    return (SEVERAL, None) if found else (OTHER, None)


def method_answers(options: list[dict], choices: list[dict]) -> list[dict]:
    """The method's answers of one text, one per order (``choices``: its choose rows): ``{"order", "written", "how",
    "option", "position", "n_shown"}`` (position: the named option's place in the order shown, 0 = first; null when no
    option is named); one answer (order null) for a text with fewer than 2 options."""
    if len(options) == 1:
        return [{"order": None, "written": options[0]["text"], "how": SINGLE, "option": options[0], "position": None,
                 "n_shown": 1}]
    if not options:
        return [{"order": None, "written": None, "how": NO_OPTIONS, "option": None, "position": None, "n_shown": 0}]
    out = []
    for c in sorted(choices, key=lambda c: c["order"]):
        how, opt = named_option(c["text"], options)
        out.append({"order": c["order"], "written": c["text"], "how": how, "option": opt,
                    "position": c["shown"].index(opt["option"]) if opt is not None else None, "n_shown": len(c["shown"])})
    return out
