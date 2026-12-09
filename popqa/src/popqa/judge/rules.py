"""The rule labeller (docs/designdoc.md, judge; the user, 2026-12-09: rules first, a model only for what they cannot
decide): one label per text, decided from the text alone (never the question's gold answers).

    no_answer   the text gives no answer: empty or nothing but punctuation once a leading "A:" is off, a refusal
                phrase ("I don't know", "I cannot", "unable to find", "no information", "there is no ...", "unclear",
                ...; a text that starts "Cannot determine", "Can't say", "Cannot find", ... with the verb in lower
                case, so titles such as "Can't Tell Me Nothing" and "Can't Buy Me Love" stay answers; curly
                apostrophes read as straight ones), or the whole text is "none", "unknown", "N/A" or "N.A."
                ("NA" stays an answer: it is a gold string of Namibia); all read after a leading "A:" is taken off
    answer      a short answer and nothing else: one line, at most MAX_WORDS words, no second sentence, no verb of a
                sentence (is, was, are, were, born, ...: "X was born in Vienna" is a sentence, not an answer), no ";"
                and no " or " (several answers); a leading "A:" (the few-shot prompt's form) and a final full stop
                are taken off the answer it records ("A: politician." -> "politician"), but not the stop of an
                abbreviation ("John F. Kennedy Jr.", "Warner Bros.")
    unsure      anything else (a sentence with the answer inside, several answers, other words): left to the model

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
                     r"answer|determine|identify|confirm|locate)|cannot be (?:determined|confirmed|found|identified)|"
                     r"unable to (?:verify|say)|no (?:information|record|records|data|known)|couldn't find|could not find|not (?:aware|able|available)|"
                     r"there (?:is|are|was|were) no|i'm sorry|i am sorry|unclear|no widely known|not publicly|"
                     r"(?:don't|do not) have (?:any )?(?:information|data|details)|no idea)\b", re.I)
EMPTY_WORDS = {"none", "unknown", "n a", "no answer"}      # "N/A" is "n a"; "NA" stays an answer (Namibia's gold "na")
PREFIX = re.compile(r"^\s*a\s*:\s*", re.I)
REFUSAL_START = re.compile(r"^(?:[Cc]annot|[Cc]an't|[Cc]an not) (?:determine|say|tell|answer|confirm|verify|find|"
                           r"be determined)\b")        # lower-case verb: "Can't Tell Me Nothing" is a title, not a refusal
NA_FORM = re.compile(r"^\s*n\s*[./]\s*a\s*\.?\s*$", re.I)       # "N/A", "N.A." (a plain "NA" stays an answer: Namibia)
SENTENCE_VERB = re.compile(r"\b(is|was|are|were|has|have|had|been|born|played|plays|directed|written|composed|"
                           r"produced|located|known|refers|belongs)\b", re.I)
SECOND_SENTENCE = re.compile(r"[a-z]{2,}[.!?]\s+\S")     # "Rock. It is ..." (not the initial in "John F. Kennedy")
ABBREVIATIONS = {"jr", "sr", "st", "co", "inc", "ltd", "corp", "bros", "dr", "mr", "mrs", "no", "vs", "u.s", "d.c"}


def label(text: str) -> tuple[str, str | None]:
    """``(label, answer)``: the text's label (module docstring) and, for ``answer``, the answer it records; else None."""
    a = PREFIX.sub("", text.translate(FOLD).strip()).strip()   # "A: none" is judged as "none"; curly apostrophes folded
    if not normal_form(a) or normal_form(a) in EMPTY_WORDS or NA_FORM.match(a) or REFUSAL.search(a) or REFUSAL_START.match(a):
        return NO_ANSWER, None
    last = a.rstrip(".").split()[-1].lower() if a.rstrip(".").split() else ""
    if a.endswith(".") and not re.search(r"\b[A-Z]\.$", a) and last not in ABBREVIATIONS:
        a = a[:-1].rstrip()
    one_line = "\n" not in a
    several = ";" in a or re.search(r"\bor\b", a)
    sentence = SECOND_SENTENCE.search(a) or SENTENCE_VERB.search(a)
    if a and one_line and len(a.split()) <= MAX_WORDS and not sentence and not several:
        return ANSWER, a
    return UNSURE, None
