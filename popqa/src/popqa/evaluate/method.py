"""What the method answers for one question text (docs/designdoc.md, choose and evaluate): per order of its choice
question, the option the written text names, read here (the choose step stores the text only).

    exact      the written text's normal form equals one option's
    contained  else, exactly one option occurs in it as whole words (common/normal.occurs_in): the fallback, recorded
    abstain    the text is "none" or a refusal (the model was told to write "none" when unsure)
    several    more than one option occurs in it ("Rodgers; Hart"; also "Georgia, not Georgia Tech": a wider option
               holding a narrower one is not preferred, since a negation would be misread)
    other      no option occurs in it (the model wrote an answer of its own)

The text is read without a leading "Answer:", the prompt's own last word, which the model repeats in about a third of
its replies (the smoke run choose/2026-12-09_qwen3-32b_starts-all.shard1of93: 281 of 804; "Answer: none" is abstain;
"Answer: Veliko Tarnovo" is exact once the label is off, though it also holds the option "Tarnovo").

A text with 1 option was not asked: that option is the method's answer (how "single"); with none, the method has no
answer (how "no_options").

A select run (popqa/select) as the method instead gives one answer per question, its pick read by option number and
checked against the text the select run stored (select_answers): "scored" (scheme A and the frequency control, which
score every option), "voted" (scheme B with at least one vote), "guessed" (scheme B's zero-vote pick, never evidence
of recognition) or "empty_pool"."""

from __future__ import annotations

import re

from ..common.normal import normal_form, occurs_in
from .scoring import is_refusal

EXACT, CONTAINED, ABSTAIN, SEVERAL, OTHER, SINGLE, NO_OPTIONS = ("exact", "contained", "abstain", "several", "other",
                                                                 "single", "no_options")
SCORED, VOTED, GUESSED, EMPTY_POOL = "scored", "voted", "guessed", "empty_pool"     # a select run's answers
NAMED = (EXACT, CONTAINED, SINGLE, SCORED, VOTED, GUESSED)          # the kinds whose answer is an option
VOTING = "comparative"                                              # the select method whose picks are votes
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
    if len(found) == 1:
        return CONTAINED, found[0]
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


def select_answers(prediction: dict, options: list[dict]) -> list[dict]:
    """The one answer of a select run's prediction (``{"method", "option", "text", "guessed", "empty_pool"}``) over the
    text's merge options; ValueError when the prediction does not fit them (a pick of another pool, an empty pool that
    is not, a guess of a method that does not vote)."""
    if prediction["empty_pool"]:
        if options or prediction["option"] is not None:
            raise ValueError(f"an empty-pool prediction for a pool of {len(options)} options")
        return [{"order": None, "written": None, "how": EMPTY_POOL, "option": None, "position": None, "n_shown": 0}]
    opt = next((o for o in options if o["option"] == prediction["option"]), None)
    if opt is None or opt["text"] != prediction["text"]:
        raise ValueError(f"the pick {prediction['option']} {prediction['text']!r} is not an option of this pool")
    if prediction["method"] != VOTING:
        if prediction["guessed"]:
            raise ValueError(f"a guessed pick of {prediction['method']!r}, which does not vote")
        how = SCORED
    else:
        how = GUESSED if prediction["guessed"] else VOTED
    return [{"order": None, "written": opt["text"], "how": how, "option": opt, "position": None,
             "n_shown": len(options)}]
