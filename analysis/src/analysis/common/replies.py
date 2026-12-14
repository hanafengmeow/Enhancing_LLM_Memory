"""How a raw reply of the names question is read before anything is scored (the user, 2026-12-14). Shared by the
final_answer analysis (which replies a reader must read) and the score analysis (what is scored).

    without_answer_prefix   a leading "Answer:" is no part of the answer: "Answer: A; B" -> "A; B"
    is_none                 the reply "none" (the names question lets the model write it): an answer with no names,
                            never a made-up name called "none"
    paragraphs              the reply's lines that are not blank, numbered from 1 by their place. A line break ends a
                            paragraph, a blank line too: the names question's answer is one ";"-separated line, so a
                            second line is always something else (an explanation, a second answer, "none")
    needs_reader            the scope of the readers (final_answer): a reply that is neither "none" nor one clean
                            ";"-separated line of names. Which of its paragraphs is the model's final answer is
                            decided by a reader, never by a rule (the user, 2026-12-14)
    last_paragraph          the rule that was proposed before that decision, "the last paragraph is the answer". It
                            decides nothing: the score analysis only counts how often it agrees with the readers

Worked examples (Qwen2.5-72B, names question, first 8 starts):
    "none"                                                     -> no reader; no names
    "Kaiming He; Jian Sun"                                     -> no reader; two names
    "A; B; C" / blank line / "However, given the instruction ...:" / blank line / "none"
                                                               -> a reader; paragraphs 1 "A; B; C", 2 "However, ...:", 3 "none"
    "A; B; C; none"                                            -> a reader (the word none beside names)
"""

from __future__ import annotations

import hashlib
import re

from shared_core.authorship.metrics.panel import PREAMBLE, REFUSAL, classify

NONE = "none"                                    # the reply the names question allows; also a label's ``final``
SCOPE_RULE = ("a reply is read by a reader unless, after a leading 'Answer:' is removed, it is empty, is 'none', or is one "
              "clean line of names: one paragraph (no line break), not a preamble or a refusal to the core's panel "
              "(classify), without the word 'none' and without any of ( ) :")
PARAGRAPH_RULE = "a paragraph is a line of the reply that is not blank, numbered from 1 (a line break ends a paragraph)"
LAST_PARAGRAPH_RULE = ("the last paragraph is the answer ('none' when it is the word none); proposed on 2026-12-14, replaced "
                       "by the readers' labels the same day, kept only to count how often it agrees with them")
_PREFIX = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)
_NONE = re.compile(r"""^["'\u2018\u2019\u201c\u201d]?none["'\u2018\u2019\u201c\u201d]?\.?$""", re.IGNORECASE)
_NONE_WORD = re.compile(r"\bnone\b", re.IGNORECASE)
_NOT_IN_A_NAME_LIST = "():"


def without_answer_prefix(text: str | None) -> str:
    """The reply without surrounding white space and without a leading "Answer:" (any case)."""
    return _PREFIX.sub("", text or "", count=1).strip()


def is_none(text: str | None) -> bool:
    """True for the reply "none": the word alone, any case, with or without quotes, a final full stop or a leading
    "Answer:". "None of the above" and "A; none" are not it."""
    return bool(_NONE.match(without_answer_prefix(text)))


def paragraphs(text: str | None) -> list[str]:
    """The reply's paragraphs in order (PARAGRAPH_RULE), each without surrounding white space; paragraph k of a label
    is ``paragraphs(text)[k - 1]``. Nothing else is removed (an "Answer:" stays in its paragraph)."""
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def needs_reader(text: str | None) -> bool:
    """True for a reply in the readers' scope (SCOPE_RULE). The finish reason plays no part: a clean line cut at the
    token limit is still a clean line (the panel drops its last name)."""
    body = without_answer_prefix(text)
    if not body or is_none(body):
        return False
    if len(paragraphs(body)) > 1 or classify(body) in (PREAMBLE, REFUSAL):
        return True
    return bool(_NONE_WORD.search(body)) or any(c in body for c in _NOT_IN_A_NAME_LIST)


def last_paragraph(text: str | None) -> int | str:
    """What LAST_PARAGRAPH_RULE would take as the answer of a reply, in a label's terms: the number of its last
    paragraph, or NONE when that paragraph is "none". ValueError for a reply without any paragraph."""
    parts = paragraphs(text)
    if not parts:
        raise ValueError("a reply without a paragraph has no last paragraph")
    return NONE if is_none(parts[-1]) else len(parts)


def text_sha256(text: str) -> str:
    """The sha256 of a reply as written (UTF-8): a label names the reply it was given for by it."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
