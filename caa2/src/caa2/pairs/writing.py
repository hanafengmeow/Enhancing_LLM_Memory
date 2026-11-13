"""The texts of one pair and what is noted about them: x as the model saw it, each side in its two writings (as given,
and every name 'initial. surname'), the name style of a side, the repeated names (the model's own, and the ones the
rewriting makes), token counts.

A name style (``style``): ``initials`` when every name's first name is an initial ("H. Ahn"), ``full`` when every
first name is written out ("Heping Zhang"), ``mixed`` when both occur, ``none`` when there are no names. The dataset
writes most true lists with initials and the model most answers with full names (3,446 build papers of split v3:
the two sides differ in style in 2,685, 78%), so the style is noted per side and the two writings are both kept: the
difference of states on the given texts holds a format part, the one on the rewritten texts does not, and the
rewritten y- is no longer what the model wrote. Nothing here decides which one a later step uses.
"""

from __future__ import annotations

import re

from shared_core.authorship.names import SEPARATOR, has_full_first_name, initial_surnames
from shared_core.prompt import open_prompt
from shared_core.vendor.matcher import NameMatcher

from .results import (AND_PREFIX, COMMA_FORM, CORRECTION, EXTRACTED, FULL, INITIALS, MIXED, NONE, NOT_NAMES, RULE,
                      SURNAME_INITIALS, TRAILING_PERIOD, Y_MINUS, Y_PLUS)

# The words of the surname particles the matcher knows ("de", "van", "der", "los", ...): a lower-case word of a name that
# is one of these is part of the surname, not a sign that the string is a sentence.
PARTICLE_WORDS = frozenset(w for p in NameMatcher().surname_particles for w in p.split())
_NAMED_AT_END = re.compile(r"\b(?:are|is)\s+([A-Z][\w.\-' ]{2,60}?)\.?$")   # "... are Robert D. Horowitz."
_AND_SPLIT = re.compile(r"\s+and\s+")
# "Ivanov A.A.", "Suresh Babu P. V." (dotted initials), "Tremblay MS", "Kato K", "Houari M S A" (the Vancouver form: 1-3
# capitals without periods, together or spaced); "Smith II" / "III" / "IV" are suffixes, not initials.
_SURNAME_INITIALS = re.compile(r"^(?P<sur>[A-Z][^\s.,]+(?:\s[A-Z][^\s.,]+){0,2})\s"
                               r"(?P<ini>[A-Z]\.(?:\s?[A-Z]\.){0,3}|[A-Z]{1,3}|[A-Z](?:\s[A-Z]){1,2})$")
_SUFFIXES = {"II", "III", "IV"}
_LOST_SURNAME = re.compile(r"^(?:[A-Z]\.\s)?(?:[A-Z]\.|[A-Z]{1,3})$")   # a rewritten name whose "surname" is initials: "F. P", "Y. MB", "D. H."
_PERIOD_AFTER_WORD = re.compile(r"(?<=[^\W\d_]{3})\.$")           # "Morozova." ; not "A.", "Yu.", "Jr." (1-2 letters: an initial or a suffix)


class StaleCorrection(ValueError):
    """A correction whose ``produced`` is not what the code produces now: it would apply to another value."""


def corrected(side: str, produced: str, corrections: dict[str, dict]) -> tuple[str, str]:
    """``(rewritten value, source)``: the corrections table's ``corrected`` for ``side`` (Y_PLUS or Y_MINUS) with source
    CORRECTION when the table has a row for this paper and side, else ``produced`` with source RULE. StaleCorrection
    when the row's ``produced`` differs from what the code produced, so a correction written against an older
    rewriting never applies silently."""
    row = corrections.get(side)
    if row is None:
        return produced, RULE
    if row["produced"] != produced:
        raise StaleCorrection(f"paper {row['paper_id']}, {side}: the table's produced value {row['produced']!r} is not what "
                              f"the code produces now, {produced!r}: check and rewrite the correction")
    return row["corrected"], CORRECTION

_INITIALS = re.compile(r"(?:[A-Z][a-z]?\.?\s*)+\.?")                 # "V. A.", "E. Yu.", "W.Q."
_GIVEN_WORD = re.compile(r"[A-Z][a-zA-Z\-']+\.?|[A-Z]\.?")           # "James", "Hee-Jong", "A."
_SINGLE_INITIAL = re.compile(r"[A-Z]\.?")
_AND = re.compile(r"(?i)^and\s+")
_STRIP = "'\",.()"


def rewritten(names: list[str]) -> str:
    """Every name 'initial. surname' (shared_core.authorship.names.initial_surnames: "Heping Zhang" -> "H. Zhang",
    "J. W. H. van Ommen" -> "J. van Ommen", "P S Aleksandrov" -> "P. Aleksandrov", a name already so unchanged),
    joined: "H. Ahn; W. Loh". Empty for no names."""
    return joined(initial_surnames(names))


def comma_form(text: str) -> tuple[list[str], int] | None:
    """The names of an answer written "Surname, Given; Surname, Given" ("Ivanov, V. A.; Kovalenko, A. I." ->
    ["V. A. Ivanov", "A. I. Kovalenko"]; "Thomson, James A.; Kalishman, Joseph" -> ["James A. Thomson", "Joseph
    Kalishman"]), read from the text itself: Step 1's splitter cut such an item at the comma too, so its names hold
    the surname and the initials as two names. An item is of the form when its one comma has a surname (1-3 words,
    none an initial) before it and a given part (initials, or 1-2 capitalised words) after it; the answer is of the form
    when at least half of its items are, and its other items stay as they are; returns the names and how many items
    were of the form. None for any other answer."""
    items = [i.strip() for i in text.split(";") if i.strip()]
    out, hits = [], 0
    for item in items:
        before, comma, after = item.partition(",")
        sur, given = before.strip().split(), after.strip()
        is_form = (comma and "," not in after and 1 <= len(sur) <= 3 and not any(_SINGLE_INITIAL.fullmatch(w) for w in sur)
                   and (_INITIALS.fullmatch(given) or (1 <= len(given.split()) <= 2
                                                       and all(_GIVEN_WORD.fullmatch(w) for w in given.split()))))
        hits += bool(is_form)
        out.append(f"{given} {' '.join(sur)}" if is_form else item)
    return (out, hits) if hits and 2 * hits >= len(items) else None


def name_at_end(sentence: str) -> str | None:
    """The name a sentence ends with after "are" or "is" ('The authors of the paper titled "..." published in 1972 are
    Robert D. Horowitz.' -> "Robert D. Horowitz"), when that part is a name (1-5 words, none lower case); else None
    ("there are no individual authors to list.")."""
    m = _NAMED_AT_END.search(sentence.strip())
    if not m:
        return None
    name = m.group(1).strip()
    words = name.split()
    return name if 1 <= len(words) <= 5 and not any(w.islower() for w in words) else None


def surname_initials(name: str) -> str | None:
    """A name written "Surname Initials" without a comma turned round ("Ivanov A.A." -> "A.A. Ivanov", "Suresh Babu
    P. V." -> "P. V. Suresh Babu", "Tremblay MS" -> "M. S. Tremblay", "Houari M S A" -> "M. S. A. Houari"), so initial_surname
    reads the surname; None for any other name ("S. S. Suresh", "David H. Ma", "Martin Luther King Jr.", "Smith III").
    Without it initial_surname takes the initials for the surname: "I. A.", "T. MS"."""
    m = _SURNAME_INITIALS.match(name.strip())
    if not m or m.group("ini") in _SUFFIXES:
        return None
    ini = m.group("ini")
    if "." not in ini:                                        # "MS", "M S A" -> "M. S.", "M. S. A." (the parser reads "MS" as a degree)
        ini = " ".join(f"{c}." for c in ini if c.isalpha())
    return f"{ini} {m.group('sur')}"


def lost_surname(rewritten_name: str) -> bool:
    """True for a rewritten name whose surname is only initials ("F. P", "Y. MB", "D. H.", "R. P."): a surname was lost
    on the way (a form the repairs do not read, or the core's initial_surname dropping a two-letter surname). The build
    refuses such a row until the corrections table corrects it (pipeline.build_rows)."""
    return bool(_LOST_SURNAME.match(rewritten_name.strip()))


def is_sentence(name: str) -> bool:
    """True for a "name" Step 1's splitter cut out of a sentence: it holds a double quote, or two or more lower-case
    words of two or more letters that are not surname particles ("does not have individual author names listed",
    "N in ancient materials"; not "J. W. H. van Ommen", not "D. kumar", not "Fu granted")."""
    if '"' in name:
        return True
    words = [w.strip(_STRIP) for w in name.split()]
    return sum(1 for w in words if w.islower() and len(w) >= 2 and w not in PARTICLE_WORDS) >= 2


def repaired(text: str, names: list[str]) -> tuple[list[str], str]:
    """The names a side is rewritten from, and the repairs applied, "" when none (the user, 2026-11-12: "改写的纠正好"):
    ``comma_form`` (the names re-read from the text, ``comma_form``; noted only when that changes them),
    ``surname_initials`` (a name "Surname Initials" without a comma turned round, ``surname_initials``), ``and_prefix``
    (a leading "and " and a trailing "." removed: "and Rainer Hell." -> "Rainer Hell"), ``not_names`` (a sentence is
    dropped, ``is_sentence``, and so is a name that Step 1 cut off a sentence item of the text at " and ": "on behalf
    of the CHARM Investigators and Committees" -> neither part; no name is invented, the verbatim text stays),
    ``extracted`` (the name a dropped sentence ends with after "are" / "is" is kept, ``name_at_end``),
    ``trailing_period`` (the period after a last word of three or more letters removed, "Elena V. Morozova." ->
    "Elena V. Morozova"; "E. Yu." and "Jr." keep theirs; the user, 2026-11-12: in the rewritten versions only). The
    string: "comma_form:3; surname_initials:2; and_prefix:1; not_names:2; extracted:1; trailing_period:1" (counts of
    names each touched), in this order."""
    notes = []
    from_text = comma_form(text)
    if from_text is not None and from_text[0] != names:
        names, hits = from_text
        notes.append(f"{COMMA_FORM}:{hits}")
    cut_off_sentences = {piece.strip() for item in text.split(";") if is_sentence(item)
                         for piece in _AND_SPLIT.split(item) if piece.strip()}
    out, n_turned, n_and, n_not, n_extracted, n_period = [], 0, 0, 0, 0, 0
    for n in names:
        turned = surname_initials(n)
        if turned:
            n, n_turned = turned, n_turned + 1
        if _AND.match(n):
            n, n_and = _AND.sub("", n).rstrip(".").strip(), n_and + 1
        if is_sentence(n) or n in cut_off_sentences:
            n_not += 1
            named = name_at_end(n)
            if named:
                out.append(named)
                n_extracted += 1
            continue
        if _PERIOD_AFTER_WORD.search(n):
            n, n_period = n[:-1], n_period + 1
        out.append(n)
    for count, code in ((n_turned, SURNAME_INITIALS), (n_and, AND_PREFIX), (n_not, NOT_NAMES), (n_extracted, EXTRACTED),
                        (n_period, TRAILING_PERIOD)):
        if count:
            notes.append(f"{code}:{count}")
    return out, "; ".join(notes)


def joined(names: list[str]) -> str:
    """The names as answer text, in order and uncapped: "H. Ahn; Wei-Yin Loh"."""
    return SEPARATOR.join(names)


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


def pair_texts(tokenizer, paper: dict, row: dict, corrections: dict[str, dict] | None = None) -> dict:
    """The text columns of a pair from a paper (title, year, authors) and its Step 1 open row (generated_text, names):
    x_text, authors, y_plus, y_plus_rewritten, y_plus_repairs, y_plus_style, y_minus, y_minus_names, y_minus_rewritten,
    y_minus_repairs, y_minus_style (of the repaired names), n_dup_y_minus (the model's own exact repeats, after the
    repairs), n_dup_rewriting (the repeats the rewriting adds), styles_differ, same_text and the five token counts. Both
    sides go through the
    same ``repaired`` (the dataset's lists hit none of the repairs on split v3's build papers). ``corrections``: the
    table's rows for this paper by side (``corrected``); the rewritten values and their token counts are the corrected
    ones, the repairs and the duplicate counts stay the rule's."""
    corrections = corrections or {}
    authors, names = list(paper["authors"]), list(row["names"])
    x = open_prompt(tokenizer, paper["title"], paper["year"])
    y_plus, y_minus = joined(authors), row["generated_text"]
    plus_names, plus_repairs = repaired(y_plus, authors)
    minus_names, minus_repairs = repaired(y_minus, names)
    y_plus_rw, plus_source = corrected(Y_PLUS, rewritten(plus_names), corrections)
    y_minus_rw, minus_source = corrected(Y_MINUS, rewritten(minus_names), corrections)
    plus_style, minus_style = style(plus_names), style(minus_names)
    return {
        "x_text": x, "authors": authors, "y_plus": y_plus, "y_plus_rewritten": y_plus_rw, "y_plus_repairs": plus_repairs,
        "y_plus_rewrite_source": plus_source, "y_plus_style": plus_style, "y_minus": y_minus, "y_minus_names": names,
        "y_minus_rewritten": y_minus_rw, "y_minus_repairs": minus_repairs, "y_minus_rewrite_source": minus_source,
        "y_minus_style": minus_style,
        "n_dup_y_minus": duplicates(minus_names), "n_dup_rewriting": duplicates(initial_surnames(minus_names)) - duplicates(minus_names),
        "styles_differ": int(plus_style != minus_style), "same_text": int(y_plus == y_minus),
        "n_tokens_x": n_tokens(tokenizer, x), "n_tokens_y_plus": n_tokens(tokenizer, y_plus),
        "n_tokens_y_plus_rewritten": n_tokens(tokenizer, y_plus_rw), "n_tokens_y_minus": n_tokens(tokenizer, y_minus),
        "n_tokens_y_minus_rewritten": n_tokens(tokenizer, y_minus_rw),
    }
