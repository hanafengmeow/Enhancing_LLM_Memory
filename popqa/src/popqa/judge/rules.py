"""The rule labeller (docs/designdoc.md, judge; the user, 2026-12-09: rules first, a model only for what they cannot
decide): one label per text, decided from the text alone (never the question's gold answers).

    no_answer   the text gives no answer: empty or nothing but punctuation once a leading "A:" is off, a refusal
                phrase ("I don't know", "I cannot", "unable to find", "no information", "there is no ...", "unclear",
                "insufficient information", "not found", ...; a text that starts "Cannot determine", "Can't say",
                ...; all read on a folded copy, curly apostrophes straight), or the whole text is "none", "unknown", "unavailable", "unspecified", "not applicable", "N/A", "N.A." or the like
                ("NA" stays an answer: it is a gold string of Namibia); all read after a leading "A:" is taken off
    (A text that echoes a question and then gives "A: <answer>" on one line is read as the answer after "A:":
    "What is Eleanor Davis's occupation? A: cartoonist" -> answer "cartoonist".)
    answer      a short answer and nothing else: one line, at most MAX_WORDS words, no second sentence, no verb of a
                sentence (is, was, are, were, born, ...: "X was born in Vienna" is a sentence, not an answer), no ";"
                and no " or " (several answers); a leading "A:" (the few-shot prompt's form) and a final full stop
                are taken off the answer it records ("A: politician." -> "politician"), but not the stop of an
                abbreviation ("John F. Kennedy Jr.", "Warner Bros.")
    unsure      anything else (a sentence with the answer inside, several answers, other words), and a refusal
                phrase in a text that looks like a title (at most MAX_WORDS words, no final full stop, the first word
                and every word but small ones such as "to", "of", "the" capitalised: "Can't Tell Me Nothing", "Unable
                to Say Goodbye", "I Don't Know", "CANNOT DETERMINE"): left to the model

Example: "Japanese cuisine" -> answer; "Charles Pergler was born in Vienna, Austria." -> unsure; "There is no widely
known public figure named Paul Garnault." -> no_answer."""

from __future__ import annotations

import re

from ..common.normal import FOLD, normal_form

ANSWER, NO_ANSWER, UNSURE = "answer", "no_answer", "unsure"
LABELS = (ANSWER, NO_ANSWER, UNSURE)
MAX_WORDS = 8
REFUSAL = re.compile(r"\b(i don't know|i do not know|i'm not sure|i am not sure|not sure|"
                     r"(?:i|we) (?:cannot|can't|can not|am unable|'m unable|are unable)|unable to (?:find|provide|"
                     r"answer|determine|identify|confirm|locate|verify|say)|cannot be (?:determined|confirmed|found|identified)|"
                     r"no (?:information|record|records|data|known)|couldn't find|could not find|not (?:aware|able|available)|"
                     r"there (?:is|are|was|were) no|i'm sorry|i am sorry|unclear|no widely known|not publicly|"
                     r"insufficient information|not found|hard to say|not specified|"
                     r"(?:don't|do not) have (?:any )?(?:information|data|details)|no idea)\b", re.I)
REFUSAL_START = re.compile(r"^(?:cannot|can't|can not) (?:determine|say|tell|answer|confirm|verify|find|identify|"
                           r"be determined)\b", re.I)
EMPTY_WORDS = {"none", "unknown", "n a", "no answer", "unavailable", "unspecified", "not applicable",
               "no answer provided", "not available", "not known", "none known"}   # "N/A" is "n a"; "NA" stays an answer
ECHO = re.compile(r"^.{3,200}\?\s*A\s*:\s*(?P<answer>.+)$", re.S)     # "What is X's occupation? A: cartoonist"
PREFIX = re.compile(r"^\s*a\s*:\s*", re.I)
NA_FORM = re.compile(r"^\s*n\s*[./]\s*a\s*\.?\s*$", re.I)       # "N/A", "N.A." (a plain "NA" stays an answer: Namibia)
SENTENCE_VERB = re.compile(r"\b(is|was|are|were|has|have|had|been|born|played|plays|directed|written|composed|"
                           r"produced|located|known|refers|belongs)\b", re.I)
SECOND_SENTENCE = re.compile(r"[a-z]{2,}[.!?]\s+\S")     # "Rock. It is ..." (not the initial in "John F. Kennedy")
ABBREVIATIONS = {"jr", "sr", "st", "co", "inc", "ltd", "corp", "bros", "dr", "mr", "mrs", "no", "vs", "u.s", "d.c"}


TITLE_SMALL_WORDS = {"a", "an", "the", "and", "but", "or", "nor", "of", "to", "in", "on", "at", "for", "by", "with",
                     "from", "as"}


def looks_like_title(a: str) -> bool:
    """A short text with no final full stop whose first word and every other word but the small ones (to, of, the, ...)
    start with a capital: "Can't Tell Me Nothing", "Unable to Say Goodbye", "I Don't Know", "CANNOT DETERMINE". A
    refusal phrase in such a text may be a title, so it is left unsure."""
    words = a.split()
    return len(words) <= MAX_WORDS and not a.rstrip().endswith(".") and words[0][:1].isupper() and all(
        not w[:1].isalpha() or w[:1].isupper() or w.lower() in TITLE_SMALL_WORDS for w in words[1:])


def label(text: str) -> tuple[str, str | None]:
    """``(label, answer)``: the text's label (module docstring) and, for ``answer``, the answer it records, as written
    (the refusal checks read a folded copy: curly quotes straight, dashes "-"; the answer keeps its own characters,
    "Côte d’Ivoire", "1918–1919"); else None."""
    a = PREFIX.sub("", text.strip()).strip()                  # "A: none" is judged as "none"
    echo = ECHO.match(a)
    if echo and "\n" not in a:
        a = echo.group("answer").strip()                      # the question echoed: the answer after its "A:"
    folded = a.translate(FOLD)
    if not normal_form(a) or normal_form(a) in EMPTY_WORDS or NA_FORM.match(folded):
        return NO_ANSWER, None
    if REFUSAL.search(folded) or REFUSAL_START.match(folded):
        return (UNSURE, None) if looks_like_title(folded) else (NO_ANSWER, None)
    last = a.rstrip(".").split()[-1].lower() if a.rstrip(".").split() else ""
    if a.endswith(".") and not re.search(r"\b[A-Z]\.$", a) and last not in ABBREVIATIONS:
        a = a[:-1].rstrip()
    one_line = "\n" not in a
    several = ";" in a or re.search(r"\bor\b", a)
    sentence = SECOND_SENTENCE.search(a) or SENTENCE_VERB.search(a)
    if a and one_line and len(a.split()) <= MAX_WORDS and not sentence and not several:
        return ANSWER, a
    return UNSURE, None
