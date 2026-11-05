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
RULE = ("the first name of a sampled answer = its text up to the first ';', when that text is exactly the panel's first "
        "name; its log p = the sum of the log p of the tokens up to and including the ';' token (an answer without ';' "
        "that stopped by itself: every token plus the end token); no first name when the answer names nobody (a cut single "
        "name included) or its first segment is not the panel's first name (a preamble)")
NO_NAME, PREAMBLE, OK = "no_name", "preamble", "ok"
REASONS = (NO_NAME, PREAMBLE)
STOP = "stop"


def first_name_of(row: dict, tokenizer) -> tuple[dict | None, str]:
    """``({"segment", "logp", "n_tokens", "tokens", "ended_by"}, "ok")`` for a sample row (``tokens``: the token ids that
    wrote it, the end token as None; one text can come from several token sequences, each a path of its own) (gen_select.sample.results.SAMPLE_COLUMNS),
    or ``(None, reason)`` with the reason in REASONS. A row without log p, or whose log p and tokens differ in length,
    whose text holds ';' while its tokens decode to none, or that has no ';' and did not stop by itself although the
    panel read a name in it, is refused (ValueError): no silent fallback."""
    text, finish = row["text"], row["finish_reason"]
    names = answer_names(text, finish)
    if not names:
        return None, NO_NAME
    segment = text.split(SEPARATOR, 1)[0]
    if segment.strip() != names[0]:
        return None, PREAMBLE
    ids, logp = row["token_ids"], row["token_logp"]
    if logp is None or len(logp) != len(ids):
        raise ValueError(f"{row['paper_id']} sample {row['sample_index']}: token_logp missing or not one per token")
    if SEPARATOR in text:
        k = tokens_to_separator(ids, tokenizer)
        return {"segment": segment.strip(), "logp": math.fsum(logp[:k]), "n_tokens": k, "tokens": tuple(ids[:k]),
                "ended_by": "separator"}, OK
    if finish != STOP or row["end_logp"] is None:        # a cut single name has no end token; the panel also drops it
        raise ValueError(f"{row['paper_id']} sample {row['sample_index']}: a name without ';' that did not stop by itself")
    return {"segment": segment.strip(), "logp": math.fsum(logp) + row["end_logp"], "n_tokens": len(ids) + 1,
            "tokens": (*ids, None), "ended_by": "end"}, OK


def tokens_to_separator(ids: list[int], tokenizer) -> int:
    """How many tokens, from the first, decode to a text that holds the first ';' (that token included)."""
    for k in range(1, len(ids) + 1):
        if SEPARATOR in tokenizer.decode(ids[:k]):
            return k
    raise ValueError("the answer's text holds ';' but its tokens decode to none")
