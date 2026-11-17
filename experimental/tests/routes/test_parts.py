"""The study routes' parts without a model: the gold-free view, option orders, the choice's letter-to-option mapping,
distinct answers, selectors and the endpoints' matching and donors."""

import pytest

from experimental.routes import arms, choice
from experimental.routes.cohort import build_row, method_view, sample_texts, top_lists
from experimental.routes.endpoints import donors_of, matched, selected
from experimental.routes.selectors import distinct


def _group():
    return {"paper_id": "p", "k": 4, "no_name_samples": [3],
            "lists": [{"list_id": 0, "samples": [0, 2], "shown_text": "A. Smith; B. Jones"},
                      {"list_id": 1, "samples": [1], "shown_text": "C. Brown"}],
            "ranks": {"total_probability": [1, 0]},
            "people": [{"spellings": {"A. Smith": [0, 2]}}, {"spellings": {"B. Jones": [0]}}, {"spellings": {"C. Brown": [1]}}]}


def test_cohort_rows_keep_gold_apart():
    assert sample_texts(_group(), 4) == ["A. Smith; B. Jones", "C. Brown", "A. Smith; B. Jones", ""]
    with pytest.raises(ValueError):
        sample_texts(_group(), 5)
    assert top_lists(_group(), 1, {"C. Brown"}) == ["A. Smith; B. Jones"]
    pair = {"paper_id": "p", "title": "T", "year": 2000, "field": "f", "citation_bin": "0-2", "block_id": 1, "x_text": "Q",
            "y_minus": "C. Brown", "finish_reason": "stop", "authors": "['Ann Smith', 'Bo Jones']"}
    row = build_row(pair, _group(), 2, 1)
    assert row["gold"] == {"authors": ["Ann Smith", "Bo Jones"]} and "gold" not in method_view(row)
    assert row["own_top_lists"] == ["A. Smith; B. Jones"]


def test_arms_refuse_a_paper_with_gold():
    with pytest.raises(ValueError, match="gold"):
        arms.ordinary(None, [{"paper_id": "p", "gold": {}}], 1)


def test_rotations_put_each_option_in_different_positions():
    rs = choice.rotations(8, 4)
    assert len(rs) == 4 and len({r.index(0) for r in rs}) == 4 and all(sorted(r) == list(range(8)) for r in rs)
    assert choice.rotations(2, 2) == [[0, 1], [1, 0]]


def test_choose_maps_letters_back_to_options(monkeypatch):
    class R:
        def __init__(self, probs):
            self.probs, self.chosen, self.mass = probs, max(probs, key=probs.get), 1.0

    def fake(model, tok, prompts, letters, batch_size=8, top_k=0):
        out = []
        for p in prompts:                       # the option written "X. Right" gets the probability, wherever it is
            line = [l for l in p.splitlines() if "X. Right" in l][0]
            hit = line[1]
            out.append(R({L: (0.9 if L == hit else 0.1 / (len(letters) - 1)) for L in letters}))
        return out

    monkeypatch.setattr(choice, "letter_readout_batch", fake)
    monkeypatch.setattr(choice, "render_chat", lambda tok, msgs: msgs[0]["content"])
    tok = lambda text, add_special_tokens=False: {"input_ids": text.split()}       # noqa: E731
    items = [{"title": "T", "year": 1, "options": [["Y. Wrong"], ["X. Right"], ["Z. Other"]]}]
    out = choice.choose(None, tok, "{title} {year}\n{options}\n{letters}", items, 3, 4)
    assert out[0]["chosen"] == 1 and out[0]["order_choices"] == [1, 1, 1] and abs(sum(out[0]["probs"]) - 1) < 1e-9


def test_distinct_and_selected():
    cands = [{"text": "Ann Smith; Bo Jones", "finish_reason": None}, {"text": "A. Smith; B. Jones", "finish_reason": None},
             {"text": "", "finish_reason": None}, {"text": "Cy Brown", "finish_reason": None}]
    ds = distinct(cands)
    assert [d["count"] for d in ds] == [2, 1] and ds[0]["members"] == [0, 1]
    for k, d in enumerate(ds):
        d.update({"answer": k, "forward_sum": [-5.0, -1.0][k], "forward_mean": [-0.5, -0.5][k]})
    assert selected(ds, None, "count")["answer"] == 0
    assert selected(ds, None, "forward_sum")["answer"] == 1
    assert selected(ds, None, "forward_mean")["answer"] == 0          # a tie: the first written
    assert selected(ds, {"answer_index": [1, 0], "chosen": 0}, "choice")["answer"] == 1
    assert selected([], None, "count") is None


def test_matched_and_donors():
    m = matched(["Ann Smith", "Bo Jones"], "A. Smith; Carl Made")
    assert m["true"] == {"Ann Smith"} and m["strict"] == set() and m["h"] == 1
    paper = {"paper_id": "p", "field": "f", "citation_bin": "0-2", "block_id": 1}
    pool = [{"paper_id": f"d{i}", "field": "f", "citation_bin": "0-2", "block_id": i % 2} for i in range(6)] + \
           [{"paper_id": "p", "field": "f", "citation_bin": "0-2", "block_id": 1},
            {"paper_id": "x", "field": "g", "citation_bin": "0-2", "block_id": 0}]
    main = donors_of(paper, pool, 5, 11, True)
    assert len(main) == 3 and all(d["block_id"] != 1 and d["paper_id"] != "p" and d["field"] == "f" for d in main)
    assert len(donors_of(paper, pool, 5, 11, False)) == 5
    assert donors_of(paper, pool, 5, 11, True) == main                 # seeded
