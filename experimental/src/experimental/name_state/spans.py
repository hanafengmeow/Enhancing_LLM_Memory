"""Where the names of an answer are: the segments between semicolons, as character spans and as token positions.

Raw on purpose: the GPU step stores every segment of every answer; which segment is a true author, a made-up name or
no name at all is decided afterwards on the CPU (labels.py), so a change of that rule needs no new GPU pass.
Example: "A. Adams; Xavier Xu; Brown" -> segments "A. Adams" (0-8), "Xavier Xu" (10-19), "Brown" (21-26); the last
token of a segment is the token that holds its last character.
"""

from __future__ import annotations

SEPARATOR = ";"


def segments(text: str) -> list[dict]:
    """``{"text", "char_start", "char_end"}`` (end exclusive) of every non-empty segment between semicolons, stripped."""
    out, start = [], 0
    for piece in text.split(SEPARATOR):
        stripped = piece.strip()
        if stripped:
            left = start + (len(piece) - len(piece.lstrip()))
            out.append({"text": stripped, "char_start": left, "char_end": left + len(stripped)})
        start += len(piece) + len(SEPARATOR)
    return out


def token_span(offsets: list[tuple[int, int]], char_start: int, char_end: int) -> tuple[int, int]:
    """``(first, last)`` token indexes of the characters ``char_start .. char_end - 1``: the tokens that hold the first
    and the last character (a token may also hold a neighbouring space or semicolon). ValueError when no token does."""
    first = next((i for i, (a, b) in enumerate(offsets) if a <= char_start < b), None)
    last = next((i for i, (a, b) in enumerate(offsets) if a <= char_end - 1 < b), None)
    if first is None or last is None or last < first:
        raise ValueError(f"no token holds the characters {char_start}..{char_end - 1}")
    return first, last


def tokens_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """The ids of a text (no special token added) and each token's character span."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
