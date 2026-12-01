"""One paper against its true authors: the panel with a hand-computed coverage and recall, the answer with each name
once, and the paper's row: the mean over the orders of the answer the model chose in each."""

import math

import pytest

from starts_choice.evaluate.endpoints import band_of, matched, once, panel_of, paper_row
from starts_choice.evaluate.results import METRICS, PAPER_COLUMNS

GOLD = ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"]


def test_coverage_and_recall_by_hand():
    """4 true authors; the answer names 1 of them and 2 made-up names: M 1, U 3, H 2 -> coverage 1/4, recall (1 - HR2)
    1/6. Without the made-up names coverage stays 1/4 and recall rises to 1/4 (decisions.md 2026-11-30: M/(M+U) is
    Coverage, 1 - HR2 is Recall)."""
    p = panel_of(matched(GOLD, "Ann Lee; Zed Nobody; Max Other"))
    assert (p["m"], p["h"], p["names"]) == (1, 2, 3) and p["coverage"] == 0.25 and p["recall"] == pytest.approx(1 / 6)
    q = panel_of(matched(GOLD, "Ann Lee"))
    assert (q["m"], q["h"], q["coverage"], q["recall"]) == (1, 0, 0.25, 0.25)
    full = panel_of(matched(GOLD, "Ann Lee; Bo Park; Cy Diaz; Di Evans"))
    assert (full["m"], full["m_strict"], full["coverage"], full["recall"]) == (4, 4, 1.0, 1.0)
    none = panel_of(matched(GOLD, ""))                                  # the empty answer: nothing named, nothing made up
    assert (none["m"], none["h"], none["names"], none["coverage"], none["recall"]) == (0, 0, 0, 0.0, 0.0)
    refusal = panel_of(matched(GOLD, "I cannot provide the authors of this paper.", "stop"))
    assert (refusal["m"], refusal["coverage"]) == (0, 0.0)


def test_strict_m_counts_levels_one_to_three_only():
    m = matched(["Ann Smith", "Bo Jones"], "A. Smith; Carl Made")        # surname + initial: level 4, not strict
    assert m["true"] == {("Ann Smith", 0)} and m["strict"] == set() and (m["h"], m["u"], m["names"]) == (1, 1, 2)
    p = panel_of(m)
    assert (p["m"], p["m_strict"], p["coverage"], p["recall"]) == (1, 0, 0.5, pytest.approx(1 / 3))
    assert panel_of(matched(["Ann Smith"], "Ann Smith"))["m_strict"] == 1


TWINS = ["Wei Wang", "Wei Wang", "Bo Li"]      # a true list that holds the same string twice (40 of split v3's 3,829 test papers)


def test_a_duplicated_true_author_counts_once_per_copy():
    """Each copy of a duplicated true author is one true author, as in the panel's M (Gemini audit SC-1, 2026-11-30:
    a set of author strings counted both copies as one, so M + U fell below the number of true authors)."""
    from shared_core.authorship.metrics.panel import panel
    for text, m, strict, h, u in (("Wei Wang; Wei Wang", 2, 2, 0, 1),               # both copies named
                                  ("Wei Wang", 1, 1, 0, 2),                         # one copy named
                                  ("Wei Wang; Wei Wang; Wei Wang", 2, 2, 1, 1),     # a third one is a made-up name
                                  ("Wei Wang; W. Wang; Bo Li", 3, 2, 0, 0)):        # the second copy at level 4: not strict
        got = matched(TWINS, text)
        p = panel_of(got)
        assert (p["m"], p["m_strict"], p["h"], got["u"]) == (m, strict, h, u), text
        assert p["m"] + got["u"] == len(TWINS) and p["coverage"] == m / 3, text
        assert p["m"] == panel(TWINS, text)["m"], text                              # the shared panel's M
    assert matched(TWINS, "Wei Wang; Wei Wang")["true"] == {("Wei Wang", 0), ("Wei Wang", 1)}
    assert matched(TWINS, "W. Wang; Wei Wang")["strict"] == {("Wei Wang", 0)}       # strict copies are numbered among themselves


def test_a_paper_with_no_true_author_is_refused():
    with pytest.raises(ValueError, match="no true author"):
        panel_of(matched([], "Ann Lee"))


def test_a_cut_answer_s_last_name_is_not_scored():
    cut = matched(GOLD, "Ann Lee; Bo Pa", "length")
    assert cut["true"] == {("Ann Lee", 0)} and cut["names"] == 1 and cut["h"] == 0


def test_bands_and_an_unknown_bin():
    assert [band_of(b) for b in ("0-2", "17-32", "33-64", "257-512", "513-1024", "4097+")] == ["<=32", "<=32", "33-512", "33-512", ">512", ">512"]
    with pytest.raises(ValueError, match="unknown citation bin"):
        band_of("many")


def test_an_answer_with_each_name_once():
    assert once("Ann Lee; Bo Park; Ann Lee; Ann  Lee.; Cy Diaz", "stop") == "Ann Lee; Bo Park; Cy Diaz"
    assert once("Ann Lee; Bo Park; Ann L", "length") == "Ann Lee; Bo Park"          # the cut last name is dropped first
    assert once("I cannot provide the authors of this paper.", "stop") == ""


# ── the paper's row ──────────────────────────────────────────────────────────────────────────────────────────────────

def _read(probs: dict):
    return {"digits": [math.log(probs.get(d, 1e-12)) for d in range(10)], "end": math.log(1e-9), "top": []}


def _question(order, shown, text, first):
    return {"paper_id": "p1", "order": order, "shift": order, "shown": shown, "n_options": len(shown), "generated_text": text,
            "first": _read(first), "second": {}}


def _paper(greedy="Zed Nobody; Zed Nobody; Ann Lee", authors=None):
    return {"paper_id": "p1", "part": "test", "group": "known", "citation_bin": "5-8", "block_id": 7,
            "greedy_text": greedy, "greedy_finish": "stop", "gold": {"authors": authors or GOLD}}


OPTIONS = [{"option": 1, "names": ["Zed Nobody", "Ann Lee"]}, {"option": 2, "names": ["Ann Lee", "Bo Park", "Max Other"]},
           {"option": 3, "names": ["Quin Wrong"]}]


def test_a_paper_s_score_is_the_mean_over_its_orders_of_the_answer_the_model_chose():
    """The user, 2026-12-01: "不同顺序的 recall 求平均", "模型选出来的答案的 recall h". 4 true authors. The greedy answer
    "Zed Nobody; Zed Nobody; Ann Lee" names 1 with 2 made-up names (recall 1/6); with each name once, 1 made-up name
    (recall 1/5). Four orders: the model wrote the numbers of options 2, 2, 3 and an answer that is no number.
    Option 2 names 2 true authors and 1 made-up name (recall 2/5), option 3 none (1 made-up name), the fourth order is
    the empty answer. Method: M (2 + 2 + 0 + 0) / 4 = 1, H (1 + 1 + 1 + 0) / 4 = 0.75, recall (0.4 + 0.4) / 4 = 0.2."""
    qs = [_question(0, [1, 2, 3], "2", {1: 0.9}), _question(1, [2, 3, 1], "1", {2: 0.9}),
          _question(2, [3, 1, 2], "1", {3: 0.9}), _question(3, [1, 2, 3], "none of them", {1: 0.9})]
    r = paper_row(_paper(), OPTIONS, qs)
    assert list(r) == list(PAPER_COLUMNS)
    assert (r["options_written"], r["options_probable"], r["orders"], r["n_options"]) == ("2 2 3 -", "1 3 2 1", 4, 3)
    assert (r["greedy_m"], r["greedy_h"], r["greedy_recall"]) == (1, 2, pytest.approx(1 / 6))
    assert (r["once_m"], r["once_h"], r["once_recall"]) == (1, 1, pytest.approx(1 / 5))
    assert (r["method_m"], r["method_h"], r["method_recall"], r["method_coverage"]) == (1.0, 0.75, pytest.approx(0.2), 0.25)
    assert r["true_share"] == 0.5                                      # 2 of the 4 orders chose an answer naming a true author
    assert r["d_m"] == 0.0 and r["d_recall"] == pytest.approx(0.2 - 1 / 6) and r["d_once_recall"] == pytest.approx(0.0)
    assert r["d_h"] == -1.25 and r["d_once_h"] == -0.25
    # beside it, by the most probable number: options 1, 3, 2, 1 -> M (1 + 0 + 2 + 1) / 4
    assert r["probable_m"] == 1.0 and r["probable_h"] == (1 + 1 + 1 + 1) / 4
    assert all(f"{a}_{x}" in r for a in ("greedy", "once", "method", "probable") for x in METRICS)
    assert (r["part"], r["group"], r["band"], r["block_id"]) == ("test", "known", "<=32", 7)


def test_a_paper_that_was_not_asked_returns_its_one_option_or_nothing():
    one = paper_row(_paper(), OPTIONS[1:2], [])
    assert (one["orders"], one["options_written"], one["method_m"], one["method_h"], one["true_share"]) == (0, "2", 2.0, 1.0, 1.0)
    none = paper_row(_paper(), [], [])
    assert (none["options_written"], none["method_m"], none["method_names"], none["n_options"], none["true_share"]) == ("-", 0.0, 0.0, 0, 0.0)
    with pytest.raises(ValueError, match="paper p1 has 3 options and no question"):          # never scored silently as empty
        paper_row(_paper(), OPTIONS, [])
