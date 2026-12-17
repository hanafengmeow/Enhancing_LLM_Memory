"""Selected options -> the answer text every method's answer is scored as (design 7.3): the selected spellings in their
option order, joined by people.results.NAME_SEPARATOR ("; "), read back with the core's name reader
(shared_core.authorship.metrics.answers.read_names, the score analysis's reader). The number of names read must equal
the number selected (the joined answer is what is scored, so only it is read: a spelling read alone as no name can be
one name inside the answer); otherwise refused, naming the paper and the first option whose prefix of the answer reads
as another number of names. A name read with another text is recorded, never refused.

Worked example (people/2026-12-09_qwen3-32b_starts-all-v3c): options 1 "Ann Lee" and 2 "Daniel Král'" selected ->
"Ann Lee; Daniel Král'", read "Ann Lee", "Daniel Král" (the reader drops a final apostrophe on an answer's last name):
recorded as changed {"candidate": 2, "raw": "Daniel Král'", "read": "Daniel Král"}.
"""

from __future__ import annotations

from collections import Counter

from shared_core.authorship.metrics.answers import read_names

from ..people.results import NAME_SEPARATOR

FINISH = "stop"                              # the text is built, never cut: the cut rule of the reader does not apply


def _chosen(options: list[dict], selected: list[int]) -> list[dict]:
    """The selected options in option order. Refused (ValueError): an option twice, a number the paper has not."""
    twice = sorted(o for o, n in Counter(selected).items() if n > 1)
    if twice:
        raise ValueError(f"options {twice} selected more than once")
    unknown = sorted(set(selected) - {o["option"] for o in options})
    if unknown:
        raise ValueError(f"options {unknown} are not options of the paper")
    keep = set(selected)
    return [o for o in options if o["option"] in keep]


def serialise(options: list[dict], selected: list[int]) -> str:
    """The answer text of a selection: the options' texts in option order, joined by NAME_SEPARATOR ("" for none)."""
    return NAME_SEPARATOR.join(o["text"] for o in _chosen(options, selected))


def _culprit(chosen: list[dict]) -> int:
    """The first option whose prefix of the joined answer reads as another number of names than options (the error path
    only: a name dropped, split or merged with an earlier one)."""
    for k in range(1, len(chosen) + 1):
        if len(read_names(NAME_SEPARATOR.join(o["text"] for o in chosen[:k]), FINISH)) != k:
            return chosen[k - 1]["option"]
    return chosen[-1]["option"]


def joined_count(options: list[dict]) -> int:
    """How many names the joined answer of every option of a pool is read as (the select step's preflight)."""
    return len(read_names(serialise(options, [o["option"] for o in options]), FINISH))


def read_back(paper_id: str, options: list[dict], selected: list[int]) -> dict:
    """``{"text", "names": the names read, in order, "changed": [{"paper_id", "candidate", "raw", "read"}]}``.
    Refused (ValueError): another number of names read than options selected (module docstring)."""
    chosen = _chosen(options, selected)
    text = NAME_SEPARATOR.join(o["text"] for o in chosen)
    names = read_names(text, FINISH)
    if len(names) != len(chosen):
        raise ValueError(f"paper {paper_id}: option {_culprit(chosen)} breaks the reading: {len(chosen)} options "
                         f"selected, {len(names)} names read from {text!r}")
    changed = [{"paper_id": paper_id, "candidate": o["option"], "raw": o["text"], "read": n}
               for o, n in zip(chosen, names) if n != o["text"]]
    return {"text": text, "names": names, "changed": changed}
