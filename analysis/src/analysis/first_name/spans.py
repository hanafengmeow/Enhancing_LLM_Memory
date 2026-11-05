"""The first name of a sampled answer as the model wrote it, with its probability from Step 1's per-token log p.

Every sampled answer of a paper starts from the same prompt, so the probability of its first name is the product of the
probabilities of the tokens that write it: the sum of their log p (gen-select Step 1 records each token's log p under
the model's own distribution, before the temperature and the top-p / top-k cut). The name is taken to end at the first
';' (the list separator of the prompt's answer form), and the ';' token is included: the event is "this first name,
then the separator", so the probability of "J. Smith" does not count "J. Smith Jr". An answer without ';' that stopped by
itself is one name followed by the end token, which is included the same way.
"""

from __future__ import annotations

import math

from shared_core.authorship.metrics.panel import answer_names

SEPARATOR = ";"
RULE = ("the first name of a sampled answer = its text up to the first ';', when the panel reads that text as the answer's "
        "first name(s) and nothing else ('Surname, Given' is one segment the panel splits in two: kept, scored as the panel "
        "scores it); its log p = the sum of the log p of the tokens up to and including the ';' token (an answer without "
        "';', one name that stopped by itself: every token plus the end token); no first name when the answer names nobody "
        "(a cut single name included), words of its first segment are in no name (a preamble), or it has no ';' and was cut at "
        "the token limit (the segment may be unfinished)")
NO_NAME, PREAMBLE, CUT, OK = "no_name", "preamble", "cut", "ok"
REASONS = (NO_NAME, PREAMBLE, CUT)
STOP = "stop"
DROPPED = str.maketrans("", "", " \t\n,")      # what the panel's splitting removes between a segment and its names


def is_the_first_names(segment: str, names: list[str]) -> bool:
    """True when the panel reads ``segment`` as the first name(s) of the answer whose names are ``names`` and nothing
    else: its own names start ``names`` and, spaces and commas apart, spell the whole segment ("Falagas, M. E." gives
    the panel's "Falagas" and "M. E."; "The authors are: A" gives "A" and leaves words over: a preamble)."""
    own = answer_names(segment)
    return bool(own) and names[:len(own)] == own and segment.translate(DROPPED) == "".join(own).translate(DROPPED)


def first_name_of(row: dict, tokenizer) -> tuple[dict | None, str]:
    """``({"segment", "logp", "n_tokens", "tokens", "ended_by"}, "ok")`` for a sample row (``tokens``: the token ids that
    wrote it, the end token as None; one text can come from several token sequences, each a path of its own) (gen_select.sample.results.SAMPLE_COLUMNS),
    or ``(None, reason)`` with the reason in REASONS. A row without log p, or whose log p and tokens differ in length,
    or whose text holds ';' while its tokens decode to none, is refused (ValueError): no silent fallback."""
    text = row["text"]
    names = answer_names(text, row["finish_reason"])
    if not names:
        return None, NO_NAME
    if SEPARATOR not in text and (row["finish_reason"] != STOP or row["end_logp"] is None):
        return None, CUT        # cut at the token limit before any ';': the segment may be unfinished (a long text the panel splits at commas)
    segment = text.split(SEPARATOR, 1)[0]
    if not is_the_first_names(segment, names):
        return None, PREAMBLE
    ids, logp = row["token_ids"], row["token_logp"]
    if logp is None or len(logp) != len(ids):
        raise ValueError(f"{row['paper_id']} sample {row['sample_index']}: token_logp missing or not one per token")
    if SEPARATOR in text:
        k = tokens_to_separator(ids, tokenizer)
        return {"segment": segment.strip(), "logp": math.fsum(logp[:k]), "n_tokens": k, "tokens": tuple(ids[:k]),
                "ended_by": "separator"}, OK
    return {"segment": segment.strip(), "logp": math.fsum(logp) + row["end_logp"], "n_tokens": len(ids) + 1,
            "tokens": (*ids, None), "ended_by": "end"}, OK


def tokens_to_separator(ids: list[int], tokenizer) -> int:
    """How many tokens, from the first, decode to a text that holds the first ';' (that token included)."""
    for k in range(1, len(ids) + 1):
        if SEPARATOR in tokenizer.decode(ids[:k]):
            return k
    raise ValueError("the answer's text holds ';' but its tokens decode to none")
