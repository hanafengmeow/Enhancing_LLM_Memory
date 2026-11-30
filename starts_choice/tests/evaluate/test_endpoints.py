"""One paper against its true authors: the panel with a hand-computed recall and jaccard, the selectors, what a pool
reaches, the donors and the rows of one paper."""

import math

import pytest

from starts_choice.evaluate.endpoints import (Matches, band_of, donor_null, donors_of, matched, panel_of, paper_rows,
                                              pool_row, pool_true, selected)

GOLD = ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"]


def test_recall_and_jaccard_by_hand():
    """4 true authors; the answer names 1 of them and 2 made-up names: M 1, U 3, H 2 -> recall 1/4, jaccard 1/6.
    Without the made-up names recall stays 1/4 and jaccard rises to 1/4: jaccard is not recall (decisions.md 2026-11-18)."""
    p = panel_of(matched(GOLD, "Ann Lee; Zed Nobody; Max Other"))
    assert (p["m"], p["h"], p["names"]) == (1, 2, 3) and p["recall"] == 0.25 and p["jaccard"] == pytest.approx(1 / 6)
    q = panel_of(matched(GOLD, "Ann Lee"))
    assert (q["m"], q["h"], q["recall"], q["jaccard"]) == (1, 0, 0.25, 0.25)
    full = panel_of(matched(GOLD, "Ann Lee; Bo Park; Cy Diaz; Di Evans"))
    assert (full["m"], full["m_strict"], full["recall"], full["jaccard"]) == (4, 4, 1.0, 1.0)
    none = panel_of(matched(GOLD, ""))                                  # the empty answer: nothing named, nothing made up
    assert (none["m"], none["h"], none["names"], none["recall"], none["jaccard"]) == (0, 0, 0, 0.0, 0.0)
    refusal = panel_of(matched(GOLD, "I cannot provide the authors of this paper.", "stop"))
    assert (refusal["m"], refusal["recall"]) == (0, 0.0)


def test_strict_m_counts_levels_one_to_three_only():
    m = matched(["Ann Smith", "Bo Jones"], "A. Smith; Carl Made")        # surname + initial: level 4, not strict
    assert m["true"] == {("Ann Smith", 0)} and m["strict"] == set() and (m["h"], m["u"], m["names"]) == (1, 1, 2)
    p = panel_of(m)
    assert (p["m"], p["m_strict"], p["recall"], p["jaccard"]) == (1, 0, 0.5, pytest.approx(1 / 3))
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
        assert p["m"] + got["u"] == len(TWINS) and p["recall"] == m / 3, text
        assert p["m"] == panel(TWINS, text)["m"], text                              # the shared panel's M
    assert matched(TWINS, "Wei Wang; Wei Wang")["true"] == {("Wei Wang", 0), ("Wei Wang", 1)}
    assert matched(TWINS, "W. Wang; Wei Wang")["strict"] == {("Wei Wang", 0)}       # strict copies are numbered among themselves


def test_a_pool_and_a_paper_s_rows_with_a_duplicated_true_author():
    one, both = {"text": "Wei Wang", "finish_reason": "stop"}, {"text": "Wei Wang; Wei Wang", "finish_reason": "stop"}
    assert [len(pool_true(Matches(), TWINS, c)[0]) for c in ([one, one], [one, both], [both, one])] == [1, 2, 2]
    paper = {**_paper("p1", 1, authors=TWINS), "greedy_text": "Wei Wang; Zed Nobody"}
    answers = [{"answer": 0, "text": "Wei Wang; Wei Wang", "finish_reason": "stop", "count": 2, "forward_sum": -1.0, "forward_mean": -0.5}]
    row = paper_rows(Matches(), paper, "ordinary", 2, answers, None, False)[0]
    assert (row["ref_m"], row["m"], row["d_m"], row["recall"]) == (1, 2, 1, pytest.approx(2 / 3))
    assert (row["recovered_ids"], row["lost_ids"], row["recovered_names"], row["lost_names"]) == (1, 0, "Wei Wang", "")
    back = paper_rows(Matches(), {**paper, "greedy_text": "Wei Wang; Wei Wang"}, "ordinary", 2, [{**answers[0], "text": "Wei Wang"}], None, False)[0]
    assert (back["ref_m"], back["m"], back["recovered_ids"], back["lost_ids"], back["lost_names"]) == (2, 1, 0, 1, "Wei Wang")


def test_a_pool_keeps_per_duplicated_author_the_most_copies_of_any_answer():
    """Two different duplicated strings (9 of split v3's 3,829 test papers): no single answer names all four copies,
    the pool does (the README's example)."""
    pairs = ["Wei Wang", "Wei Wang", "Bo Li", "Bo Li"]
    xx, yy, x = ({"text": t, "finish_reason": "stop"} for t in ("Wei Wang; Wei Wang", "Bo Li; Bo Li", "Wei Wang"))
    assert [len(pool_true(Matches(), pairs, c)[0]) for c in ([xx], [xx, yy], [x, yy], [x, x])] == [2, 4, 3, 1]
    assert pool_true(Matches(), pairs, [xx, yy])[1] == {("Wei Wang", 0), ("Wei Wang", 1), ("Bo Li", 0), ("Bo Li", 1)}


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


def test_matches_remembers_each_text(monkeypatch):
    from starts_choice.evaluate import endpoints
    calls = []
    monkeypatch.setattr(endpoints, "matched", lambda a, t, f=None: calls.append(t) or {"true": set()})
    score = Matches()
    score(GOLD, "x", "stop"), score(GOLD, "x", "stop"), score(GOLD, "x", "length"), score(GOLD[:1], "x", "stop")
    assert calls == ["x", "x", "x"]                                     # the same true list, text and finish reason: once


def test_pool_true_is_the_union_over_the_candidates():
    cands = [{"text": "Ann Lee; Zed Nobody", "finish_reason": "stop"}, {"text": "B. Park", "finish_reason": "stop"},
             {"text": "", "finish_reason": "stop"}]
    true, strict = pool_true(Matches(), GOLD, cands)
    assert true == {("Ann Lee", 0), ("Bo Park", 0)} and strict == {("Ann Lee", 0)}


def _paper(pid, block, field="f", b="0-2", authors=("Ann Lee",)):
    return {"paper_id": pid, "field": field, "citation_bin": b, "block_id": block, "group": "known",
            "gold": {"authors": list(authors)}, "greedy_text": "Zed Nobody; Ann Lee", "greedy_finish": "stop"}


def test_donors_are_other_papers_of_another_author_block_seeded():
    paper = _paper("p", 1)
    stratum = [_paper(f"d{i}", i % 2) for i in range(8)] + [paper]      # d1, d3, d5, d7 share the paper's block
    got = donors_of(paper, stratum, 3, 11)
    assert len(got) == 3 and all(d["block_id"] == 0 and d["paper_id"] != "p" for d in got)
    assert got == donors_of(paper, list(reversed(stratum)), 3, 11)      # seeded, whatever the order given
    assert {d["paper_id"] for d in donors_of(paper, stratum, 5, 11)} == {"d0", "d2", "d4", "d6"}      # at most what there is
    assert donors_of(paper, [paper], 5, 11) == []


def test_the_donor_null_counts_other_papers_true_authors_in_the_pool():
    cands = [{"text": "Ann Lee; Eve Stone", "finish_reason": "stop"}, {"text": "Gus Hill", "finish_reason": "stop"}]
    donors = [_paper("a", 2, authors=("Eve Stone", "Gus Hill")), _paper("b", 3, authors=("Hal Young",))]
    assert donor_null(Matches(), cands, donors) == {"donors": 2, "donor_true": 1.0, "donor_any": 0.5}
    empty = donor_null(Matches(), cands, [])
    assert empty["donors"] == 0 and math.isnan(empty["donor_true"]) and math.isnan(empty["donor_any"])


def _answers():
    return [{"answer": 0, "text": "Ann Lee; Bo Park", "finish_reason": "stop", "count": 2, "forward_sum": -5.0, "forward_mean": -0.5},
            {"answer": 1, "text": "Cy Brown", "finish_reason": "stop", "count": 1, "forward_sum": -1.0, "forward_mean": -0.5},
            {"answer": 2, "text": "Di Evans", "finish_reason": "stop", "count": 2, "forward_sum": -9.0, "forward_mean": -3.0}]


def test_selectors_and_their_ties():
    ds = _answers()
    assert selected(ds, None, "count")["answer"] == 0                  # 2 = 2: the first written
    assert selected(ds, None, "forward_sum")["answer"] == 1
    assert selected(ds, None, "forward_mean")["answer"] == 0           # -0.5 = -0.5: the first written
    shown = {"answer_index": [2, 0, 1]}                                # the options, by count then first written
    assert [selected(ds, {**shown, "chosen": c}, "choice")["answer"] for c in (0, 1, 2)] == [2, 0, 1]     # the chosen option, not the first
    assert selected(ds, None, "choice")["answer"] == 0                 # asked, one option shown: the most written
    assert selected([], None, "count") is None
    with pytest.raises(KeyError):
        selected(ds, None, "longest")


def test_the_rows_of_one_pool_by_hand():
    """The README's worked example: the reference names 1 of 4 true authors and 1 made-up name; count returns
    'Ann Lee; Bo Park' (M 2, H 0); forward_sum returns 'Cy Brown' (M 0, H 1): the reference's true author is lost."""
    paper = {**_paper("p1", 1, authors=GOLD), "citation_bin": "33-64"}
    rows = paper_rows(Matches(), paper, "ordinary", 2, _answers(), {"answer_index": [2, 0, 1], "chosen": 0}, True)
    assert [r["selector"] for r in rows] == ["count", "forward_sum", "forward_mean", "choice"]
    count, fsum, _, choice = rows
    assert (count["arm"], count["k"], count["band"], count["group"], count["block_id"], count["answer"]) == ("ordinary", 2, "33-512", "known", 1, 0)
    assert (count["ref_m"], count["ref_h"], count["ref_names"], count["ref_recall"], count["ref_jaccard"]) == (1, 1, 2, 0.25, 0.2)
    assert (count["m"], count["h"], count["names"], count["recall"], count["jaccard"]) == (2, 0, 2, 0.5, 0.5)
    assert (count["d_m"], count["d_h"], count["d_names"], count["d_recall"]) == (1, -1, 0, 0.25) and count["d_jaccard"] == pytest.approx(0.3)
    assert (count["recovered_ids"], count["lost_ids"], count["recovered_names"], count["lost_names"]) == (1, 0, "Bo Park", "")
    assert (count["rescued"], count["lost"]) == (0, 0)
    assert (fsum["m"], fsum["h"], fsum["d_m"], fsum["lost_ids"], fsum["lost_names"], fsum["rescued"], fsum["lost"]) == (0, 1, -1, 1, "Ann Lee", 0, 1)
    assert (choice["answer"], choice["m"], choice["recovered_names"], choice["lost_names"]) == (2, 1, "Di Evans", "Ann Lee")
    second = paper_rows(Matches(), paper, "ordinary", 2, _answers(), {"answer_index": [2, 0, 1], "chosen": 1}, True)[3]
    assert (second["selector"], second["answer"], second["m"], second["h"], second["recovered_names"]) == ("choice", 0, 2, 0, "Bo Park")


def test_an_unasked_choice_is_never_reported_and_an_empty_pool_returns_the_empty_answer():
    paper = {**_paper("p1", 1, authors=GOLD), "greedy_text": "Zed Nobody", "greedy_finish": "stop"}
    rows = paper_rows(Matches(), paper, "starts", 16, _answers(), None, False)
    assert [r["selector"] for r in rows] == ["count", "forward_sum", "forward_mean"]
    assert (rows[0]["ref_m"], rows[0]["m"], rows[0]["rescued"], rows[0]["lost"]) == (0, 2, 1, 0)       # rescued: M 0 -> 2
    empty = paper_rows(Matches(), paper, "starts", 8, [], None, True)
    assert len(empty) == 4 and all(r["answer"] is None and (r["m"], r["h"], r["names"], r["recall"]) == (0, 0, 0, 0.0) for r in empty)
    assert all(r["d_h"] == -1 and r["rescued"] == 0 and r["lost"] == 0 for r in empty)


def test_the_pool_row_by_hand():
    paper = _paper("p1", 1, authors=GOLD)
    cands = [{"text": "Ann Lee; Zed Nobody", "finish_reason": "stop", "prompt_tokens": 10, "new_tokens": 5, "overhead_tokens": 9},
             {"text": "B. Park; Eve Stone", "finish_reason": "stop", "prompt_tokens": 10, "new_tokens": 6, "overhead_tokens": 9}]
    row = pool_row(Matches(), paper, "starts", 2, cands, _answers()[:2], [_paper("a", 2, authors=("Eve Stone",))])
    assert (row["pool_true"], row["pool_strict"], row["covered"], row["covered_strict"]) == (2, 1, 1, 1)
    assert (row["tokens"], row["distinct"]) == (10 + 5 + 10 + 6 + 9, 2)
    assert (row["donors"], row["donor_true"], row["donor_any"]) == (1, 1.0, 1.0) and (row["arm"], row["k"], row["band"]) == ("starts", 2, "<=32")
    nothing = pool_row(Matches(), paper, "starts", 2, [{**cands[0], "text": "Zed Nobody"}], [], [])
    assert (nothing["pool_true"], nothing["covered"], nothing["donors"]) == (0, 0, 0) and math.isnan(nothing["donor_true"])
