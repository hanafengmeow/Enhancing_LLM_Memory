"""Paper authorship and PopQA item scorers for format_changing evaluation.

PopQA helpers preserve exact parity with popqa's scoring, normal_form, and
NO_ANSWER refusal rules (without importing popqa).
"""

from __future__ import annotations

import re
import unicodedata

from shared_core.authorship.metrics.answers import matched_gold_indices, score_answer
from shared_core.authorship.metrics.panel import panel

from format_changing.common.parsers import popqa_bibtex_readouts

_ARTICLES = ("the", "a", "an")
_KEPT = "+#"
_FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
})
_MAX_TITLE_WORDS = 8
_REFUSAL = re.compile(
    r"\b(i don't know|i do not know|i'm not sure|i am not sure|not sure|"
    r"(?:i|we) (?:cannot|can't|can not|am unable|'m unable|are unable)|"
    r"unable to (?:find|provide|answer|determine|identify|confirm|locate|verify|say)|"
    r"cannot be (?:determined|confirmed|found|identified)|"
    r"no (?:information|record|records|data|known)|couldn't find|could not find|"
    r"not (?:aware|able|available)|there (?:is|are|was|were) no|i'm sorry|i am sorry|"
    r"unclear|no widely known|not publicly|insufficient information|not found|"
    r"hard to say|not specified|"
    r"(?:don't|do not) have (?:any )?(?:information|data|details)|no idea)\b",
    re.I,
)
_REFUSAL_START = re.compile(
    r"^(?:cannot|can't|can not) (?:determine|say|tell|answer|confirm|verify|find|identify|be determined)\b",
    re.I,
)
_EMPTY_WORDS = frozenset({
    "none", "unknown", "n a", "no answer", "unavailable", "unspecified",
    "not applicable", "no answer provided", "not available", "not known", "none known",
})
_ECHO = re.compile(r"^.{3,200}\?\s*A\s*:\s*(?P<answer>.+)$", re.S)
_PREFIX = re.compile(r"^\s*a\s*:\s*", re.I)
_NA_FORM = re.compile(r"^\s*n\s*[./]\s*a\s*\.?\s*$", re.I)
_TITLE_SMALL_WORDS = frozenset({
    "a", "an", "the", "and", "but", "or", "nor", "of", "to", "in", "on", "at", "for", "by", "with", "from", "as",
})


def score_paper_item(
    gold_authors: list[str],
    extracted_answer: str,
    finish_reason: str,
    *,
    include_raw: bool = True,
) -> dict:
    """Score one paper authorship prediction with score_answer and optional raw DUA panel."""
    out = dict(score_answer(gold_authors, extracted_answer, finish_reason))
    out["extracted_answer"] = extracted_answer
    out["matched_indices"] = matched_gold_indices(gold_authors, extracted_answer, finish_reason)
    if include_raw:
        raw = panel(gold_authors, extracted_answer, finish_reason)
        out["m_raw"] = raw["m_raw"]
        out["h_raw"] = raw["h_raw"]
        out["u_raw"] = raw["u_raw"]
        out["recall_raw"] = 1.0 - raw["hr2_raw"]
        out["any_raw"] = int(raw["m_raw"] >= 1)
    return out


def clean_golds(golds: list[str]) -> list[str]:
    """Strip Unicode Cf format chars, collapse whitespace, and deduplicate non-empty golds."""
    out: list[str] = []
    for g in golds:
        cleaned = "".join(ch for ch in g if unicodedata.category(ch) != "Cf")
        cleaned = " ".join(cleaned.split())
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def first_line(reply: str) -> str:
    """Drop a single leading double newline and return text before the first newline."""
    r = reply[2:] if reply.startswith("\n\n") else reply
    return r.split("\n")[0]


def main_correct(reply: str, golds: list[str]) -> bool:
    """Mallen et al. containment rule on first_line(reply) against cleaned gold strings."""
    pred = first_line(reply)
    return any(g in pred or g.lower() in pred or g.capitalize() in pred for g in clean_golds(golds))


def normal_form(text: str) -> str:
    """Canonical lowercase alphanumeric normal form matching popqa.common.normal."""
    t = unicodedata.normalize("NFKC", text).translate(_FOLD).lower().strip()
    t = t.lstrip("".join(ch for ch in set(t) if not ch.isalnum()))
    out: list[str] = []
    last_idx = len(t) - 1
    for i, ch in enumerate(t):
        if ch == ".":
            keep = 0 < i < last_idx and t[i - 1].isdigit() and t[i + 1].isdigit()
            out.append("." if keep else "")
        elif ch == "'":
            out.append("")
        else:
            out.append(ch if (ch.isalnum() or ch.isspace() or ch in _KEPT) else " ")
    words = "".join(out).split()
    raw = t.split()
    if raw and raw[0] in _ARTICLES and len(words) > 1 and len(words[1]) >= 2:
        words = words[1:]
    return " ".join(words)


def looks_like_title(text: str) -> bool:
    """Return True for short Title-Case strings without a final full stop."""
    words = text.split()
    if not words:
        return False
    return (
        len(words) <= _MAX_TITLE_WORDS
        and not text.rstrip().endswith(".")
        and words[0][:1].isupper()
        and all(
            not w[:1].isalpha() or w[:1].isupper() or w.lower() in _TITLE_SMALL_WORDS
            for w in words[1:]
        )
    )


def _is_no_answer(reply: str) -> bool:
    a = _PREFIX.sub("", reply.strip()).strip()
    echo = _ECHO.match(a)
    if echo and "\n" not in a:
        a = echo.group("answer").strip()
    folded = a.translate(_FOLD)
    norm_a = normal_form(a)
    if not norm_a or norm_a in _EMPTY_WORDS or _NA_FORM.match(folded):
        return True
    if _REFUSAL.search(folded) or _REFUSAL_START.match(folded):
        return not looks_like_title(folded)
    return False


def is_refusal(reply: str) -> bool:
    """Return True when reply is 'none' or matches PopQA's NO_ANSWER refusal rules."""
    return normal_form(reply) == "none" or _is_no_answer(reply)


def is_short_alias(golds: list[str]) -> bool:
    """Return True when any cleaned gold answer has length <= 2."""
    return any(len(g) <= 2 for g in clean_golds(golds))


def is_question_echo(question: str, golds: list[str]) -> bool:
    """Return True when any cleaned gold answer appears case-insensitively inside question."""
    q = question.lower()
    return any(g.lower() in q for g in clean_golds(golds))


def score_popqa_item(
    row: dict,
    extracted_answer: str,
    *,
    trimmed_text: str | None = None,
    cell: str | None = None,
    is_diag_bibtex: bool = False,
) -> dict:
    """Score one PopQA row with diagnostic quality columns and optional separate BibTeX readouts."""
    del cell
    golds = row["possible_answers"]
    pred = first_line(extracted_answer)
    out: dict = {
        "extracted_answer": extracted_answer,
        "main_correct": int(main_correct(extracted_answer, golds)),
        "pred_words": len(pred.split()),
        "pred_chars": len(pred),
        "is_refusal": int(is_refusal(extracted_answer)),
        "is_short_alias": int(is_short_alias(golds)),
        "is_question_echo": int(is_question_echo(row["question"], golds)),
    }
    if is_diag_bibtex:
        readouts = popqa_bibtex_readouts(trimmed_text or "")
        out["parsed_bibtex_names"] = readouts["parsed_bibtex_names"]
        out["raw_bibtex_field"] = readouts["raw_bibtex_field"]
        out["parsed_bibtex_correct"] = int(main_correct(readouts["parsed_bibtex_names"], golds))
        out["raw_bibtex_correct"] = int(main_correct(readouts["raw_bibtex_field"], golds))
    return out
