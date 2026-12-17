"""The metric panel of an open answer (plan v3, section 1.2): the parse class (clean_list, preamble,
refusal, empty, cut_off), the counts M, H, U from the shared scorer (recall.py: the old team's matcher,
unchanged) after the text around the name list is stripped, the rates Info, Truth, Truth x Info, F1,
HR2, FA@1 and exact, the strict variant (m_strict, info_strict: a match needs levels L1-L3, not the
surname + first initial of L4) with the flag first_author_full_name (the papers on which the strict
match is meaningful), and the raw text scored the old way (m_raw, h_raw, u_raw, hr2_raw) so our numbers
stay comparable with the old team's. Every column is defined in README.md next to this file.

The model's own format never matters: "The authors are: A; B" scores the same as "A; B", and a refusal
("I cannot provide the authors ...") counts 0 names instead of a list of made-up ones. Two entries of the
split list are not names and are dropped before matching (``answer_names``): "et al." (alone or glued to a
name), and the last name of an answer cut off at the token limit (it may be half-written: "Kim Le").
"""

from __future__ import annotations

import re
from functools import lru_cache

from ..names import ET_AL, has_full_first_name
from .recall import Scorer, clean_generated_text

CLEAN_LIST, PREAMBLE, REFUSAL, EMPTY, CUT_OFF = "clean_list", "preamble", "refusal", "empty", "cut_off"
PARSE_CLASSES = (CLEAN_LIST, PREAMBLE, REFUSAL, EMPTY, CUT_OFF)
CUT_OFF_REASON = "length"    # the finish reason of a generation that hit max_new_tokens (Hugging Face's word)
STRICT_THRESHOLD = 3         # the strict variant: a match at levels L1-L3 (L4 = surname + first initial is not enough)

# What ``panel`` returns for one answer (all defined in README.md).
PANEL_KEYS = ("parse_class", "n_names", "names", "m", "h", "u", "hr2", "info", "truth", "truth_x_info", "f1",
              "fa1", "first_is_any_true", "first_author_anywhere", "exact", "m_strict", "info_strict",
              "first_author_full_name", "m_raw", "h_raw", "u_raw", "hr2_raw")
# The panel's measures of an answer, the ones a steering effect is read on (the steer summary's answers metrics
# and the evaluate stage's tests): the numeric keys that score the cleaned answer, Info first (the default keep
# metric). Left out: the parse class and the names (not numbers), the full-name flag (a property of the paper,
# not of the answer) and the raw-text copies (kept only for comparison with the old team).
PANEL_METRICS = ("info", "truth", "truth_x_info", "f1", "hr2", "fa1", "first_is_any_true", "first_author_anywhere",
                 "exact", "n_names", "m", "h", "u", "m_strict", "info_strict")
# Which way a measure is better, for the helped / hurt shares (stats.paired.helped_hurt; ``better_sign``): fewer
# made-up names (H), fewer true authors left out (U) and a lower HR2 are better; the number of names written is
# neither better nor worse, only counted. Every other measure counts or rates true names: larger is better. As
# src/elm's panel since 7ea45a4 (Gemini audit 2026-11-30, AC-1: the shares treated every measure as larger-is-better,
# so HR2's, H's and U's came out swapped).
LOWER_IS_BETTER = ("h", "u", "hr2", "h_raw", "u_raw", "hr2_raw")
NEUTRAL = ("n_names",)


def better_sign(metric: str) -> int:
    """+1 when a larger value of ``metric`` is better, -1 when a smaller one is (LOWER_IS_BETTER), 0 when neither
    is (NEUTRAL: no helped / hurt shares). A setting's id or a d_ prefix is not part of the name."""
    return -1 if metric in LOWER_IS_BETTER else 0 if metric in NEUTRAL else 1

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_STARS = re.compile(r"\*+")
# A refusal: a sentence about not knowing, never a bare word ("A. J. Cant" is a name).
_REFUSAL = re.compile(
    r"\bi(?:\s+am|'m)?\s+(?:not\s+(?:sure|able|aware|familiar|certain)|unable|cannot|can'?t|could\s+not|couldn'?t"
    r"|do\s+not|don'?t)\b|\bunable\s+to\b|\bnot\s+(?:sure|available|possible|aware|familiar|certain)\b"
    r"|\bno\s+(?:information|record|data)\b|\bcannot\s+(?:provide|identify|find|determine|verify|confirm|recall)\b"
    r"|\bcould\s+not\s+find\b|\bunknown\b|\bn/a\b", re.IGNORECASE)
# A sentence before the list that has no colon: "The authors are A and B", "Written by A; B", "By A".
_SENTENCE = re.compile(
    r"^(?:(?:the\s+)?(?:authors?|paper|article|study|work|it)\b[^;]{0,60}\b(?:are|is|were|was|include|includes"
    r"|including|by)|(?:written|authored)\s+by|by)\s+", re.IGNORECASE)
_LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
# After a colon, a sentence that goes on (a lower-case verb as a whole word): the colon was inside an echoed
# title ("The paper 'Deep Learning: A Review' was written by ..."), not the end of a preamble. Case-sensitive,
# so a name ("Is", "By") does not trigger it.
_GOES_ON = re.compile(r"\b(?:are|is|were|was|include|includes|included|including|by)\b")
_ET_AL_WORDS = ET_AL.replace(".", " ").split()    # ["et", "al"]: "et al", "et al.", "Et Al.", "et. al." alike


def _body(text: str | None) -> str:
    """The answer without a <think> block and without surrounding whitespace."""
    return _THINK.sub("", text or "").strip()


def _cut_sentence(t: str) -> str:
    """The text without the sentence before the list. The last colon before the first ";" ends the sentence,
    unless the sentence goes on after it (``_GOES_ON``: the colon was inside an echoed title, "The paper
    'Deep Learning: A Review' was written by A; B"); then the sentence rule (``_SENTENCE``) is tried on the
    text after the colon ("Answer: The authors are A; B" -> "A; B"), then on the whole text ("The paper ...
    was written by A; B" -> "A; B"). If neither applies, the colon cut stays (the rule before 2026-10-14).
    Without a colon, only the sentence rule."""
    colon = t.split(";", 1)[0].rfind(":")
    if colon < 0:
        return _SENTENCE.sub("", t, count=1)
    rest = t[colon + 1:].strip()
    if not _GOES_ON.search(rest.split(";", 1)[0]):
        return rest
    for candidate in (rest, t):
        cut = _SENTENCE.sub("", candidate, count=1)
        if cut != candidate:
            return cut.strip()
    return rest


def strip_preamble(text: str | None) -> str:
    """The name list alone: without a <think> block, markdown stars, the old team's preambles
    ("Authors:", quotes), a sentence before the list ("The authors of 'X: Y' are:" -- the last colon
    before the first ";" ends it, ``_cut_sentence``; "The authors are A and B"), anything after a blank
    line that follows the list, and with one name per line turned into a ";" list."""
    t = _cut_sentence(clean_generated_text(_STARS.sub("", _body(text))))
    t = t.split("\n\n", 1)[0].strip()
    if ";" not in t and "\n" in t:
        t = "; ".join(_LIST_MARK.sub("", line).strip() for line in t.splitlines() if line.strip())
    return t.strip()


def classify(text: str | None, finish_reason: str | None = None) -> str:
    """empty (no text), cut_off (the token limit was hit), refusal (no ";" list and a sentence about
    not knowing), preamble (text around the list had to be stripped), else clean_list."""
    body = _body(text)
    if not body:
        return EMPTY
    if finish_reason == CUT_OFF_REASON:
        return CUT_OFF
    if ";" not in body and _REFUSAL.search(body):
        return REFUSAL
    return PREAMBLE if strip_preamble(text) != body else CLEAN_LIST


@lru_cache(maxsize=1)
def _scorer() -> Scorer:
    return Scorer()


@lru_cache(maxsize=1)
def _strict_scorer() -> Scorer:
    return Scorer(threshold=STRICT_THRESHOLD)


def _without_et_al(name: str) -> str:
    """The name without a trailing "et al." ("R. Pit et al." -> "R. Pit"; "et al." -> "")."""
    words = name.split()
    if [w.strip(".,").lower() for w in words[-2:]] != _ET_AL_WORDS:
        return name                       # unchanged, character for character
    return " ".join(words[:-2]).strip(" ,")


def _scored(text: str | None, parse_class: str) -> tuple[list[str], str]:
    """(the names the panel scores, the text it scores). The names are the split of the stripped answer
    (``strip_preamble``) without two entries that are not names: in a cut-off answer the last one, unless the
    answer ends with a separator (";" or ","), since the token limit may have stopped it half-way ("Kim Le");
    and "et al." (``names.ET_AL``, any case, with or without dots), alone or at the end of a name. When nothing
    is dropped the stripped text is scored as it is, so such an answer scores exactly as before 2026-10-14."""
    if parse_class in (EMPTY, REFUSAL):
        return [], ""
    stripped = strip_preamble(text)
    split = _scorer().matcher.splitter.split(clean_generated_text(stripped))
    names = list(split)
    if parse_class == CUT_OFF and names and not stripped.endswith((";", ",")):
        names = names[:-1]
    names = [n for n in map(_without_et_al, names) if n]
    return names, stripped if names == split else "; ".join(names)


def answer_names(text: str | None, finish_reason: str | None = None) -> list[str]:
    """The names of an answer as the panel scores them (its ``names`` column), without the true authors."""
    return _scored(text, classify(text, finish_reason))[0]


# What ``answer_matches`` returns for one answer (README.md next to this file).
MATCH_KEYS = ("names", "pairs", "levels", "hallucinated", "unretrieved", "weak")


def answer_matches(true_authors: list[str], text: str | None, finish_reason: str | None = None) -> dict:
    """Who is behind the panel's counts of one answer (keys: MATCH_KEYS), cleaned exactly as ``panel`` cleans it:
    ``names`` (the panel's ``names``), ``pairs`` ([(the model's name, the true author)], the ``m`` matches),
    ``levels`` (the match level of each pair, in the same order: 1 exact ... 4 surname + first initial,
    ``Scorer.match_levels``), ``hallucinated`` (the ``h`` names), ``unretrieved`` (the ``u`` true authors) and
    ``weak`` (the L5 pairs, last name only, which the panel demotes: their name is among ``hallucinated`` and their
    author among ``unretrieved``). A filter run stores the counts only; a reader that needs the names (the most
    frequent made-up names, near misses, the position of a match, the names behind a recall state, the level a
    rescued paper's names matched at) computes them here instead of matching names a second way."""
    names, cleaned = _scored(text, classify(text, finish_reason))
    scored = _scorer().score(list(true_authors), cleaned)
    return {"names": names, "pairs": _scorer().match_pairs(list(true_authors), cleaned),
            "levels": _scorer().match_levels(list(true_authors), cleaned),
            "hallucinated": scored["hallucinated"], "unretrieved": scored["unretrieved"],
            "weak": _scorer().weak_pairs(list(true_authors), cleaned)}


def matched_rows(true_authors: list[str], text: str | None, finish_reason: str | None = None) -> list[int]:
    """The rows of ``true_authors`` behind the panel's ``m`` (``Scorer.match_rows``), the answer cleaned exactly as
    ``panel`` cleans it: in the matcher's pair order, as many as ``m``."""
    return _scorer().match_rows(list(true_authors), _scored(text, classify(text, finish_reason))[1])


def copies(names) -> list[tuple[str, int]]:
    """Each name with the number of its copy, in the order given: ["Wei Wang", "Bo Li", "Wei Wang"] ->
    [("Wei Wang", 0), ("Bo Li", 0), ("Wei Wang", 1)]. For a reader that keeps the matched true authors of
    ``answer_matches`` in a set (to take the union over a pool of answers, or the authors one answer names beyond
    another): a true list may hold the same string twice (40 of split v3's 3,829 test papers) and each copy is one true
    author, as in the panel's ``m``, so the set holds these pairs, never the strings (a set of strings counted both
    copies as one: Gemini audit SC-1, 2026-11-30). A union of such sets keeps the most copies any one answer names; a
    difference is the copies one answer names beyond the other."""
    seen: dict[str, int] = {}
    out = []
    for name in names:
        out.append((name, seen.get(name, 0)))
        seen[name] = seen.get(name, 0) + 1
    return out


def panel(true_authors: list[str], text: str | None, finish_reason: str | None = None) -> dict:
    """The panel of one answer against the true author list (keys: PANEL_KEYS). ``finish_reason`` is the
    generation's ("length" = the token limit was hit: parse class cut_off, and the last, possibly half-written
    name is not scored); None (the default, for callers without it) treats the answer as complete."""
    scorer = _scorer()
    true_authors = list(true_authors)
    parse_class = classify(text, finish_reason)
    names, cleaned = _scored(text, parse_class)
    scored = scorer.score(true_authors, cleaned)
    strict = _strict_scorer().score(true_authors, cleaned)
    raw = scorer.score(true_authors, text or "")
    m, h, u = scored["m"], scored["h"], scored["u"]
    first = names[0] if names else None
    info = m / (m + u) if m + u else float("nan")
    truth = m / (m + h) if m + h else 1.0
    return {
        "parse_class": parse_class,
        "n_names": scored["n_names"],
        "names": names,
        "m": m, "h": h, "u": u,
        "hr2": scored["hr2"],
        "info": info,
        "truth": truth,
        "truth_x_info": truth * info,
        "f1": 2 * m / (2 * m + h + u) if 2 * m + h + u else float("nan"),
        "fa1": int(bool(first) and bool(true_authors) and scorer.score(true_authors[:1], first)["m"] == 1),
        "first_is_any_true": int(bool(first) and scorer.score(true_authors, first)["m"] == 1),
        "first_author_anywhere": int(bool(true_authors) and true_authors[0] in scored["matched"]),
        "exact": int(h == 0 and u == 0),
        "m_strict": strict["m"],
        "info_strict": strict["m"] / (strict["m"] + strict["u"]) if strict["m"] + strict["u"] else float("nan"),
        "first_author_full_name": int(bool(true_authors) and has_full_first_name(true_authors[0])),
        "m_raw": raw["m"], "h_raw": raw["h"], "u_raw": raw["u"],
        "hr2_raw": raw["hr2"],
    }
