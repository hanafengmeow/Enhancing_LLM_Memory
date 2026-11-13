"""What each stored segment is, decided on the CPU after the GPU step (evaluator side: the true authors are used here
and nowhere in the GPU step).

A segment is matched with the names the metric panel reads in its answer (shared_core...panel.answer_matches, the one
matcher of the project). Kinds:

    true        the panel pairs the name with a true author (its match level 1-4 is kept)
    made_up     the panel counts the name as not an author
    weak        a last-name-only match the panel demotes: left out of both kinds
    repeat      a second writing of a name already counted as true in this answer: left out
    unaligned   the answer's segments are not the panel's names one to one (a preamble, a comma split, a refusal): left out

A made-up name is also marked `elsewhere`: its surname + first initial (names.author_key) is that of a true author of
another build or tune paper, a proxy for "a real researcher, wrong paper" (it is no proof of identity: an initial and
a surname can be two people), and `elsewhere_same_field` when such a paper is of the same field.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from shared_core.authorship.metrics.panel import answer_matches
from shared_core.authorship.names import author_key, valid_key

TRUE, MADE_UP, WEAK, REPEAT, UNALIGNED = "true", "made_up", "weak", "repeat", "unaligned"


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def author_index(papers: dict[str, dict]) -> dict[str, dict[str, set]]:
    """``{author key: {"papers": ids, "fields": fields}}`` over every true author of the given papers."""
    index = defaultdict(lambda: {"papers": set(), "fields": set()})
    for p in papers.values():
        for name in p["authors"]:
            key = author_key(name)
            if valid_key(key):
                index[key]["papers"].add(p["paper_id"])
                index[key]["fields"].add(p["field"])
    return index


def label_answer(paper: dict, text: str, finish_reason: str | None, segment_texts: list[str], index: dict) -> list[dict]:
    """One ``{"kind", "level", "elsewhere", "elsewhere_same_field"}`` per segment, in order."""
    m = answer_matches(paper["authors"], text, finish_reason)
    names = m["names"]
    segs = segment_texts[:-1] if finish_reason == "length" and len(segment_texts) == len(names) + 1 else segment_texts
    if len(segs) != len(names) or any(_norm(a) != _norm(b) for a, b in zip(segs, names)):
        return [{"kind": UNALIGNED, "level": None, "elsewhere": None, "elsewhere_same_field": None} for _ in segment_texts]
    levels = defaultdict(list)
    for (name, _), level in zip(m["pairs"], m["levels"]):
        levels[name].append(level)
    weak = Counter(name for name, _ in m["weak"])
    seen_true, out = set(), []
    for name in names:
        if levels[name]:
            out.append({"kind": TRUE, "level": levels[name].pop(0), "elsewhere": None, "elsewhere_same_field": None})
            seen_true.add(name)
        elif weak[name]:
            weak[name] -= 1
            out.append({"kind": WEAK, "level": None, "elsewhere": None, "elsewhere_same_field": None})
        elif name in seen_true:
            out.append({"kind": REPEAT, "level": None, "elsewhere": None, "elsewhere_same_field": None})
        else:
            hit = index.get(author_key(name))
            others = hit is not None and bool(hit["papers"] - {paper["paper_id"]})
            out.append({"kind": MADE_UP, "level": None, "elsewhere": others,
                        "elsewhere_same_field": others and paper["field"] in hit["fields"]})
    out += [{"kind": UNALIGNED, "level": None, "elsewhere": None, "elsewhere_same_field": None}] * (len(segment_texts) - len(names))
    return out
