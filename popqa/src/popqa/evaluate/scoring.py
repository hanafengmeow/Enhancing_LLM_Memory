"""The score of one reply against a question's gold strings (docs/designdoc.md, evaluate): Mallen et al.'s rule as
their code has it (dataset_facts.md section 12), the only score (the user, 2026-12-14: score as the prior work does;
the papers that use PopQA after it, Self-RAG, CRAG, InstructRAG, keep this containment rule). The reply's first line
after a leading blank line is dropped; correct when some gold string is in it as written, in lower case or capitalised.

Gold strings are cleaned first: invisible format characters removed (zero-width and direction marks), white space
collapsed, empty strings left out (26 WITQA rows hold one, which would accept any reply).

Example: gold ["Vienna", "Wien"]; "Charles Pergler was born in Vienna, Austria." is correct (it contains "Vienna");
"Viennese" and "Paris" are wrong."""

from __future__ import annotations

import unicodedata

from ..common.normal import normal_form
from ..judge.rules import NO_ANSWER, label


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


def is_refusal(reply: str) -> bool:
    return normal_form(reply) == "none" or label(reply)[0] == NO_ANSWER
