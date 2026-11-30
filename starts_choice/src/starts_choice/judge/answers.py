"""What the judge is asked and what counts as an answer: the prompt for one paper's candidates, the JSON schema the
answer is bound to, and the check that turns an answer into one label per candidate (or refuses it)."""

from __future__ import annotations

import json

from .results import BROKEN, NAMES, NAMES_PLUS_TEXT, NO_NAMES

CODES = {"N": NAMES, "T": NAMES_PLUS_TEXT, "X": NO_NAMES, "B": BROKEN}       # the one-letter code of each label in a judge's answer
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["codes", "names"], "properties": {
    "codes": {"type": "string"},
    "names": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "names"],
                                         "properties": {"n": {"type": "integer"}, "names": {"type": "array", "items": {"type": "string"}}}}}}}


def prompt_text(template: str, texts: list[str]) -> str:
    """The judge's prompt for one paper's candidates: each as a JSON object ``{"n": place, "text": ...}`` on its own
    line, so no candidate's own quotes, line breaks or numbers can be read as the frame."""
    lines = "\n".join(json.dumps({"n": i, "text": t}, ensure_ascii=False) for i, t in enumerate(texts))
    return template.format(n=len(texts), candidates=lines)


def parse_answer(text: str, n: int) -> tuple[list[str], list]:
    """``(labels, names)`` of a judge's answer for ``n`` candidates, each in the candidates' order. The answer is a JSON
    object ``{"codes": "0N 1T 2X ...", "names": [{"n": 1, "names": [...]}]}``: one item per candidate, its number and
    the letter of its label (CODES), so every candidate is answered by its number at a quarter of the tokens of one
    JSON object each; and the names of each candidate coded T. ValueError when the text is no such JSON, the items are
    not exactly the numbers 0 .. n-1 in order each with a letter of CODES, a names entry is for no candidate of the
    paper or is the second one of its candidate, or a candidate coded T has no names (no entry, an empty list, an
    empty string). Names given for a candidate of another code are not kept (``names`` is None there; the raw answer
    holds them)."""
    try:
        answer = json.loads(text)
        codes, given = answer["codes"], answer["names"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"no JSON object with codes and names: {e!r}") from None
    if not isinstance(codes, str) or not isinstance(given, list):
        raise ValueError("codes is not a string or names is not a list")
    items = codes.split()
    if len(items) != n or any(it[:-1] != str(i) or it[-1:] not in CODES for i, it in enumerate(items)):
        raise ValueError(f"{len(items)} items, not the numbers 0 to {n - 1} in order, each with one of {'/'.join(CODES)}: {codes[:120]!r}")
    labels = [CODES[it[-1]] for it in items]
    by_n: dict[int, object] = {}
    for e in given:
        k = e.get("n") if isinstance(e, dict) else None
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < n or k in by_n:
            raise ValueError(f"a names entry for no candidate, or a second one for the same candidate: {json.dumps(e)[:120]}")
        by_n[k] = e.get("names")
    names = []
    for i, label in enumerate(labels):
        got = by_n.get(i)
        if label == NAMES_PLUS_TEXT and not (isinstance(got, list) and got and all(isinstance(x, str) and x.strip() for x in got)):
            raise ValueError(f"candidate {i}: coded T without its names ({got!r})")
        names.append(got if label == NAMES_PLUS_TEXT else None)
    return labels, names
