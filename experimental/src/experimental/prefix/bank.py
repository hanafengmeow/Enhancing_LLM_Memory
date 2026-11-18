"""The prefix bank: the next eligible forced starts after the initial pool's, and the partial answer each one gives.

Eligible starts are routes.generate.answer_starts' list for the same prompt (stop tokens and white-space-only tokens
left out, displayed text deduplicated): the initial pool used eligible 1..k, the bank takes k+1..k+n. The stored pool's
token ids must be that list's first k, in order, or the bank is refused (a different model or prompt policy).

A prefix is the greedy continuation of a forced start up to ``cap`` new tokens, cut before the first token whose text
holds a list delimiter (";" or a line break), on whole tokens. Its action says what happened:
  delimiter  a delimiter came within the cap: the prefix is the first name (a partial answer); "split" when the
             delimiter's token also carried the end of the name (that piece is not in the prefix, Codex review 2026-11-18)
  eos        the answer ended within the cap: the prefix is the whole answer
  cap        no delimiter and no end within the cap: a name may be cut, so its first name is unknown for novelty
The generated tokens are kept as they are, so a continuation resumes from the exact ids, never re-tokenized text.
"""

from __future__ import annotations

from shared_core.authorship.metrics.panel import answer_names
from shared_core.authorship.names import shown_key, valid_key

DELIMITERS = (";", "\n")


def next_starts(stored: list[dict], ranked: list[dict], n: int) -> list[dict]:
    """The ``n`` eligible starts after the stored ones: each with ``eligible`` (1-based position in the eligible list)
    and the raw vocabulary ``rank``. ``stored``: the initial pool's starts in order ({"token_id", ...})."""
    k = len(stored)
    if [s["token_id"] for s in ranked[:k]] != [s["token_id"] for s in stored]:
        raise ValueError("the stored starts are not the first eligible starts of this model and prompt")
    if len(ranked) < k + n:
        raise ValueError(f"{len(ranked)} eligible starts, {k + n} needed")
    return [{**s, "eligible": k + 1 + i} for i, s in enumerate(ranked[k:k + n])]


def cut_prefix(token_texts: list[str], finish_reason: str) -> dict:
    """Where a forced start's continuation (its generated tokens, decoded one by one, up to the cap) is cut: the number
    of generated tokens kept, and the action. The kept span is whole tokens before the first token holding a delimiter;
    the caller decodes start + kept tokens jointly, so the shown prefix and the scored tokens are the same span.
    ``split`` is True when the delimiter token also held text before the delimiter (that text is dropped, logged)."""
    for i, t in enumerate(token_texts):
        if any(d in t for d in DELIMITERS):
            head = t.split(";")[0].split("\n")[0]
            return {"kept": i, "action": "delimiter", "split": bool(head.strip())}
    return {"kept": len(token_texts), "action": "eos" if finish_reason == "stop" else "cap", "split": False}


def first_key(text: str) -> str | None:
    """The shown key (surname + first initial) of the first name the panel's splitter finds in a text, or None."""
    for n in answer_names(text, "stop"):
        k = shown_key(n)
        if valid_key(k):
            return k
    return None


def pool_keys(texts: list[tuple[str, str]]) -> set[str]:
    """Every name key the initial pool's answers hold ((text, finish_reason) pairs): what the pool already tried."""
    out = set()
    for text, finish in texts:
        for n in answer_names(text, finish):
            k = shown_key(n)
            if valid_key(k):
                out.add(k)
    return out
