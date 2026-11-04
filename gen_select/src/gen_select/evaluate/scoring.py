"""One paper's answers scored the prior work's way, plus what the pooled list needs (Step 4, gen_select/docs/designdoc.md).

Per answer (``score_answer``): the panel's counts (shared_core.authorship.metrics.panel, the prior work's splitter and
matcher, level 1-4): n_names (names written), M (true authors named), H (made-up names), U (true authors not named);
the prior work's rates from those counts (shared_core.vendor.metrics: HR2 = (H + U) / (M + H + U), HR4 = H / (M + H),
null when the answer names nobody, HR5 = U / (M + U), perfect = H = U = 0); and named_any = M > 0.

For the pooled list of several answers (estimators.py), each answer also keeps:
- ``matched``: which true authors it named, as a multiset of the paper's author strings (the true list minus the
  scorer's unretrieved ones), so M of an answer is its size and M of several answers is the size of their union;
- ``names``: the names it wrote (the spellings the pooled list groups into people, estimators.py), and
  ``matched_names``: those of them paired with a true author. The matcher cleans the whole text it scores once more
  (recall.clean_generated_text strips quotes at its ends), so when the panel dropped a cut-off last name or an
  "et al.", the new last name may reach a pair without its closing quote ("Ada Lovelace'" written, "Ada Lovelace"
  paired; T=1.6, 2026-11-04): a paired name is mapped back to the panel name that cleans to it; none refuses.

Example (true authors "Ada Lovelace", "C. Babbage"): the answer "A. Lovelace; John Smith" has n_names 2, M 1, H 1,
U 1, HR2 2/3, HR4 1/2, HR5 1/2, perfect 0, matched {"Ada Lovelace"}, matched_names {"A. Lovelace"}.
"""

from __future__ import annotations

from collections import Counter

from shared_core.authorship.metrics.panel import answer_matches, panel
from shared_core.authorship.metrics.recall import clean_generated_text
from shared_core.vendor.metrics import hr2, hr4, hr5, perfect_recall

METRICS = ("n_names", "m", "h", "u", "hr2", "hr4", "hr5", "perfect", "named_any")


def rates(n_names: float, m: float, h: float, u: float) -> dict:
    """The metrics of one list from its counts (METRICS order); HR4 is NaN for a list with no name (vendor.hr4)."""
    return {"n_names": n_names, "m": m, "h": h, "u": u, "hr2": hr2(m, h, u), "hr4": hr4(m, h, u), "hr5": hr5(m, h, u),
            "perfect": perfect_recall(m, h, u), "named_any": float(m > 0)}


def score_answer(true_authors: list[str], text: str | None, finish_reason: str | None) -> dict:
    """One answer: its METRICS (counts from the panel) and ``matched`` (Counter of true author strings), ``names``
    (the names the panel scores) and ``matched_names`` (those of them paired with a true author)."""
    p = panel(true_authors, text, finish_reason)
    a = answer_matches(true_authors, text, finish_reason)
    matched = Counter(true_authors) - Counter(a["unretrieved"])
    return {**rates(p["n_names"], p["m"], p["h"], p["u"]), "matched": matched, "names": a["names"],
            "matched_names": {_panel_name(name, a["names"], text) for name, _ in a["pairs"]}}


def _panel_name(paired: str, names: list[str], text: str | None) -> str:
    """The panel's name behind a paired name: itself, else the first panel name the matcher's cleaning turns into it
    (module docstring); refuses when there is none."""
    if paired in names:
        return paired
    for name in names:
        if clean_generated_text(name) == paired:
            return name
    raise ValueError(f"paired name {paired!r} is none of the answer's names {names!r} (text {text!r})")


def score_paper(true_authors: list[str], answers: list[tuple[str | None, str | None]]) -> list[dict]:
    """The paper's answers ``[(text, finish_reason), ...]`` in sample order, each scored (``score_answer``)."""
    return [score_answer(true_authors, text, reason) for text, reason in answers]
