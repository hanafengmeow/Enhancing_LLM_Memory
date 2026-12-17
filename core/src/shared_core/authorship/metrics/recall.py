"""Score an open-question answer against the true author list.

This file mirrors the old team's code EXACTLY, so our numbers can be compared
with the "Dreaming Up Authors" paper:

  * ``clean_generated_text`` -- same logic as ``clean_generated_text`` in
    ``src/dua/probing/stages/stage2_score.py`` (old repo).
  * ``Scorer.score`` -- same rules as ``Evaluator.evaluate`` in
    ``src/dua/evaluate/pipeline.py`` (old repo): a matched pair counts only if
    its match level is <= ``evaluation.match_level_threshold`` (4 = last name
    + first initial). A weaker pair (L5 = last name only) is "demoted" on both
    sides: the true author goes to U and the model's name goes to H.

Counts per paper
  M = matched      true authors the model named correctly
  H = hallucinated names the model gave that are not true authors
  U = unretrieved  true authors the model did not give

Rates: the vendored ``vendor/metrics.py`` (HR1..HR5) and ``perfect`` (H == 0
and U == 0). HR2 = (H + U) / (M + H + U) is the one we use for the "can't say"
rule. Like the old team, a rate with a zero denominator is NaN (for example HR4
when the model gave no names at all). Every metric is defined in README.md
next to this file.
"""

from __future__ import annotations

import re

from ...common.config import load_config
from ...vendor import metrics
from ...vendor.matcher import NameMatcher
from ...vendor.splitter import NameSplitter

# What ``Scorer.score`` returns for one answer (all defined in README.md).
SCORE_KEYS = ("m", "h", "u", "hr1", "hr2", "hr3", "hr4", "hr5", "perfect", "n_names",
              "matched", "hallucinated", "unretrieved")


class SemicolonNameSplitter(NameSplitter):
    """The vendored splitter plus the semicolon rule of the old team's stage 2.

    The old repo has TWO splitters. ``dua/evaluate/splitter.py`` (the one in
    ``vendor/``) splits on commas only; it scored the closed models, whose
    answers were comma lists. The open models (Qwen3, Mistral) were asked for
    a SEMICOLON list and were scored by ``dua/probing/scholar_utils.py``,
    whose ``NameSplitter.split`` first splits on ``;`` and then sends every
    chunk through the same comma pipeline. Our prompt is the open-model
    prompt, so we need that rule; without it "A; B; C" is read as one name.

    This subclass adds only that rule, so ``vendor/`` stays unedited.
    """

    def split(self, author_string: str) -> list[str]:
        if not author_string or not author_string.strip():
            return []
        if ";" in author_string:
            names: list[str] = []
            for chunk in author_string.split(";"):
                if chunk.strip():
                    names.extend(super().split(chunk.strip()))
            return names
        return super().split(author_string)


def clean_generated_text(text: str | None) -> str:
    """Strip model artifacts before matching (copied from stage2_score.py).

    * removes a ``<think>...</think>`` block if thinking was not fully off
    * removes a preamble like ``Authors:`` / ``The authors of <paper>:``
    * strips quotes and a leading ``;`` or ``,`` before the first name

    Known limit, kept on purpose so we match the old team: the preamble
    pattern does NOT remove "The authors are: ..." (there is no rule for the
    word "are"). Such an answer keeps its preamble glued to the first name,
    which is then scored as a made-up name. The cluster smoke test checks that
    the model answers with names only; metrics/panel.py classes such answers
    before matching for the new pipeline.
    """
    if text is None:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"(?i)^(the\s+)?authors?\s*(of[^:]*)?:\s*", "", text.strip())
    text = text.strip().strip('"').strip("'").lstrip(";,\uff0c\uff1b").strip()
    return text


def match_level_value(label: str) -> float:
    """``"L3.5_full_component_swapped"`` -> ``3.5`` (same as the old repo)."""
    return float(label.split("_")[0][1:])


class Scorer:
    """Stateless scorer. Build it once and reuse it for every paper."""

    def __init__(self, threshold: float | None = None):
        cfg = load_config()["evaluation"]
        self.threshold = (
            float(cfg["match_level_threshold"]) if threshold is None else float(threshold)
        )
        self.matcher = NameMatcher()
        # Swap in the semicolon-aware splitter (see SemicolonNameSplitter).
        self.matcher.splitter = SemicolonNameSplitter()

    def _pairs(self, gold: list[str], answer_text: str) -> tuple[dict, list[dict], list[dict]]:
        """(the matcher's result, the strong pairs, the weak pairs) of an answer: strong pairs count as
        matches; weak pairs (L5) are demoted on both sides."""
        cleaned = clean_generated_text(answer_text)
        raw = self.matcher.find_matches(list(gold), cleaned)
        strong, weak = [], []
        for pair in raw["matches"]:
            bucket = strong if match_level_value(pair["match_level"]) <= self.threshold else weak
            bucket.append(pair)
        return raw, strong, weak

    def match_pairs(self, gold: list[str], answer_text: str) -> list[tuple[str, str]]:
        """The matched pairs behind ``m``: ``[(the model's name, the true author)]``, the same pairs ``score``
        counts (levels up to the threshold), so the position of a matched name in the answer can be read."""
        return [(p["llm_author"], p["gt_author"]) for p in self._pairs(gold, answer_text)[1]]

    def match_levels(self, gold: list[str], answer_text: str) -> list[float]:
        """The match level of each pair of ``match_pairs``, in the same order (1 = exact ... 4 = surname + first
        initial; 3.5 = the full given name with its components swapped), so a reader can tell a rescued name
        matched exactly from one that matched on the initial only."""
        return [match_level_value(p["match_level"]) for p in self._pairs(gold, answer_text)[1]]

    def match_rows(self, gold: list[str], answer_text: str) -> list[int]:
        """The true author's row in ``gold`` (the matcher's ``gt_index``) of each pair of ``match_pairs``, in the same
        order (the matcher's pair order, not sorted here): one row per match, so as many rows as ``score``'s ``m``,
        and two equal strings of ``gold`` stay two rows. Read-only: the pairs are the matcher's, unchanged."""
        return [p["gt_index"] for p in self._pairs(gold, answer_text)[1]]

    def weak_pairs(self, gold: list[str], answer_text: str) -> list[tuple[str, str]]:
        """The pairs above the threshold (L5, the last name only): ``[(the model's name, the true author)]``;
        ``score`` demotes them (the name counts in ``h``, the author in ``u``)."""
        return [(p["llm_author"], p["gt_author"]) for p in self._pairs(gold, answer_text)[2]]

    def score(self, gold: list[str], answer_text: str) -> dict:
        """Compare the model's answer with the true author list.

        Returns a dict with the counts (m, h, u), the rates (hr1..hr5,
        perfect), ``n_names`` (how many names the model gave) and the three
        name lists (matched, hallucinated, unretrieved).
        """
        raw, strong, weak = self._pairs(gold, answer_text)

        matched = [p["gt_author"] for p in strong]
        hallucinated = list(raw["hallucinated_llm"]) + [p["llm_author"] for p in weak]
        unretrieved = [u["gt_author"] for u in raw["unmatched_gt"]] + [p["gt_author"] for p in weak]

        m, h, u = len(matched), len(hallucinated), len(unretrieved)
        return {
            "m": m,
            "h": h,
            "u": u,
            "hr1": metrics.hr1(m, h, u),
            "hr2": metrics.hr2(m, h, u),
            "hr3": metrics.hr3(m, h, u),
            "hr4": metrics.hr4(m, h, u),
            "hr5": metrics.hr5(m, h, u),
            "perfect": int(metrics.perfect_recall(m, h, u)),
            "n_names": int(raw["n_llm_names"]),
            "matched": matched,
            "hallucinated": hallucinated,
            "unretrieved": unretrieved,
        }
