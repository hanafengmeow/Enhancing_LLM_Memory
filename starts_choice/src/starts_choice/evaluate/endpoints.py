"""The read of one paper against its true authors (evaluator side only): the panel of an answer, and the paper's row:
what the method returns against the paper's greedy answer (the run's model's own: pipeline.greedy_baseline).

    panel      true authors named (M; strict M = matches at levels L1-L3), made-up names (H), names written,
               coverage = M / (M + U) and recall = 1 - HR2 = M / (M + U + H) (docs/decisions.md, 2026-11-30: M/(M+U)
               is Coverage, always shown with H; 1 - HR2 is Recall, as in the prior work)
    greedy     the greedy answer as written (``paper["greedy_text"]``: Step 1's stored answer for Qwen3-32B, candidate 0 of
               the model's starts answer runs for any other model): ``greedy_*``, the zero of ``d_*``
    once       the same answer with each name once (``once_*``, the zero of ``d_once_*``). An option shows each name
               once (lists step), so the method's made-up names, and with them its recall, are compared fairly with
               this one. The true authors named are almost always the same in both; they differ where a repeat itself
               was matched to a true author (the true list holds one name twice, or the matcher pairs the repeat with
               another true author: 2 of Qwen3-32B's 9,108 stored greedy answers, code review)
    method     the mean, over the paper's orders, of the panel of the answer the model chose in each order, the option
               behind the number it wrote (the user, 2026-12-01: "不同顺序的 recall 求平均", "模型选出来的答案的
               recall h"); an order whose answer is no number of the question counts as the empty answer (no name,
               M 0): ``method_*``
    probable   the same mean by the number with the highest probability as a whole, kept beside it: ``probable_*``

A paper that was not asked (fewer than two options) returns its one option, or the empty answer when it has none; a
paper with two options or more and no question never reaches this module (pipeline.check_questions refuses the run).
"""

from __future__ import annotations

from shared_core.authorship.metrics.panel import STRICT_THRESHOLD, answer_matches, answer_names, copies
from shared_core.authorship.questions.numbered import one_line

from .reading import READINGS, order_choice
from .results import BANDS, METRICS

SHOWN_JOIN = "; "


def band_of(citation_bin: str) -> str:
    """The citation band of a citation bin (BANDS); an unknown bin is refused, never put into a band silently."""
    for band, bins in BANDS.items():
        if citation_bin in bins:
            return band
    raise ValueError(f"unknown citation bin {citation_bin!r}")


def matched(authors: list[str], text: str, finish_reason=None) -> dict:
    """The true authors a text names (all levels, and L1-L3 only; each a (true author, copy) pair of the panel's
    ``copies``, so that a true list holding the same string twice counts each copy), its made-up names, the true
    authors it leaves out and its names."""
    m = answer_matches(authors, text, finish_reason)
    true = set(copies(t for _, t in m["pairs"]))
    strict = set(copies(t for (_, t), lvl in zip(m["pairs"], m["levels"]) if lvl <= STRICT_THRESHOLD))
    return {"true": true, "strict": strict, "h": len(m["hallucinated"]), "u": len(m["unretrieved"]),
            "names": len(m["names"])}


def panel_of(m: dict) -> dict:
    """METRICS of one matched answer. A paper with no true author is refused, not scored 0.

    Worked example: 4 true authors, the answer names 1 of them and 2 made-up names: M 1, U 3, H 2; coverage 1/4 =
    0.25, recall 1/6 = 0.167. Without the 2 made-up names coverage stays 0.25 and recall rises to 0.25."""
    g = len(m["true"]) + m["u"]
    if g == 0:
        raise ValueError("a paper with no true author")
    return {"m": len(m["true"]), "m_strict": len(m["strict"]), "h": m["h"], "names": m["names"],
            "coverage": len(m["true"]) / g, "recall": len(m["true"]) / (g + m["h"])}


def once(text: str, finish_reason) -> str:
    """An answer with each name once, as an option shows it (lists step, REPEAT_RULE): its names as the scores read
    them, a name whose text on one line stood before taken out, joined by "; "."""
    return SHOWN_JOIN.join(dict.fromkeys(one_line(n) for n in answer_names(text, finish_reason)))


def paper_row(paper: dict, options: list[dict], questions: list[dict]) -> dict:
    """The row of one paper (results.PAPER_COLUMNS). ``paper``: an input row with its gold part; ``options``: the
    paper's option rows of the lists run; ``questions``: its rows of the choose runs ([] for a paper not asked)."""
    gold = paper["gold"]["authors"]
    by_number = {o["option"]: o for o in options}
    cache: dict = {}

    def panel(option) -> dict:
        """The panel of an option of the paper (None: the empty answer), each scored once. The questions show the
        paper's options and no other (pipeline.check_questions)."""
        if option not in cache:
            cache[option] = panel_of(matched(gold, SHOWN_JOIN.join(by_number[option]["names"]) if option is not None else "", "stop"))
        return cache[option]

    if questions:
        chosen = {reading: [order_choice(q, reading) for q in questions] for reading in READINGS}
    else:                                  # not asked (pipeline.check_questions: fewer options than choose asks about):
        chosen = {reading: [options[0]["option"] if options else None] for reading in READINGS}      # its one option, or nothing
    mean = {reading: {x: sum(panel(o)[x] for o in picks) / len(picks) for x in METRICS} for reading, picks in chosen.items()}
    greedy = panel_of(matched(gold, paper["greedy_text"], paper["greedy_finish"]))
    once_ = panel_of(matched(gold, once(paper["greedy_text"], paper["greedy_finish"]), "stop"))
    method = mean["written"]
    return {"paper_id": paper["paper_id"], "part": paper["part"], "group": paper["group"], "citation_bin": paper["citation_bin"],
            "band": band_of(paper["citation_bin"]), "block_id": paper["block_id"], "n_options": len(options),
            "orders": len(questions),
            "options_written": " ".join("-" if o is None else str(o) for o in chosen["written"]),
            "options_probable": " ".join("-" if o is None else str(o) for o in chosen["probable"]),
            "true_share": sum(panel(o)["m"] > 0 for o in chosen["written"]) / len(chosen["written"]),
            **{f"greedy_{x}": greedy[x] for x in METRICS}, **{f"once_{x}": once_[x] for x in METRICS},
            **{f"method_{x}": method[x] for x in METRICS}, **{f"probable_{x}": mean["probable"][x] for x in METRICS},
            **{f"d_{x}": method[x] - greedy[x] for x in METRICS}, **{f"d_once_{x}": method[x] - once_[x] for x in METRICS}}
