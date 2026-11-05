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
RULE = ("the first name of a sampled answer = its text up to the first ';', when the panel reads that text as exactly one "
        "name, the answer's first, spelt with the segment's letters ('Iqbal, S.' = 'S. Iqbal'); its log p = the sum of the log p of the tokens up to and including the ';' token (an answer without "
        "';', one name that stopped by itself: every token plus the end token); no first name when the answer names nobody "
        "(a cut single name included), its first segment is not one name (a preamble, a comma list without ';', a sentence, "
        "'Surname, Given' the panel splits in two), or it has no ';' and was cut at the token limit (the segment may be unfinished)")
NO_NAME, NOT_ONE_NAME, CUT, OK = "no_name", "not_one_name", "cut", "ok"
REASONS = (NO_NAME, NOT_ONE_NAME, CUT)
STOP = "stop"
DROPPED = str.maketrans("", "", " \t\n,")      # what the panel's splitting removes between a segment and its names


def is_one_name(segment: str, names: list[str]) -> bool:
    """True when the panel reads ``segment`` as exactly one name, the answer's first (``names[0]``), spelt with the
    segment's own letters: "Iqbal, S." is the panel's "S. Iqbal" (the same letters, reordered); "Falagas, M. E." gives two
    names, "A, B, C" three, a refusal sentence none, and "The authors are: A" gives "A" with words left over (a preamble)."""
    own = answer_names(segment)
    return (len(own) == 1 and own[0] == names[0]
            and sorted(segment.translate(DROPPED)) == sorted(own[0].translate(DROPPED)))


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
    if not is_one_name(segment, names):
        return None, NOT_ONE_NAME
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
