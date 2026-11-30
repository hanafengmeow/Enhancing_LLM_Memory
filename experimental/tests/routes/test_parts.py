"""The study routes' parts without a model: the gold-free view, option orders, the choice's letter-to-option mapping,
distinct answers, selectors and the endpoints' matching and donors."""

import pytest

from experimental.routes import arms, choice
from experimental.routes.cohort import build_row, method_view, stored_samples, top_lists
from experimental.routes.endpoints import donors_of, matched, selected
from experimental.routes.selectors import choice_items, distinct


def _group():
    return {"paper_id": "p", "lists": [{"list_id": 0, "shown_text": "A. Smith; B. Jones"}, {"list_id": 1, "shown_text": "C. Brown"}],
            "ranks": {"total_probability": [1, 0]}}


def _samples():
    return [{"paper_id": "p", "sample_index": i, "text": t, "finish_reason": f, "n_tokens": n}
            for i, (t, f, n) in enumerate([("Ann Smith; Bo Jones", "stop", 7), ("C. Brown", "stop", 4),
                                           ("A. Smith; B. Jo", "length", 96), ("", "stop", 0)])]


def test_cohort_rows_keep_gold_and_evaluation_apart():
    rows = list(reversed(_samples()))
    assert [s["sample_index"] for s in stored_samples(rows)] == [0, 1, 2, 3]
    assert stored_samples(rows, 3)[2] == {"sample_index": 2, "text": "A. Smith; B. Jo", "finish_reason": "length", "n_tokens": 96}
    with pytest.raises(ValueError):
        stored_samples(rows, 5)
    with pytest.raises(ValueError):
        stored_samples(rows[:-1])                             # sample 0 missing: a gap in the indices
    assert top_lists(_group(), 1, {"C. Brown"}) == ["A. Smith; B. Jones"]
    pair = {"paper_id": "p", "title": "T", "year": 2000, "field": "f", "citation_bin": "0-2", "block_id": 1, "x_text": "Q",
            "y_minus": "C. Brown", "finish_reason": "stop", "authors": "['Ann Smith', 'Bo Jones']"}
    row = build_row(pair, _group(), _samples(), 2, 1)
    assert row["gold"] == {"authors": ["Ann Smith", "Bo Jones"]}
    assert [s["text"] for s in row["ordinary_samples"]] == ["Ann Smith; Bo Jones", "C. Brown"]
    assert len(row["evaluation"]["history_samples"]) == 4 and row["evaluation"]["own_top_lists"] == ["A. Smith; B. Jones"]
    assert not {"gold", "evaluation"} & set(method_view(row))


def test_arms_refuse_a_paper_with_gold_or_evaluation():
    for key in ("gold", "evaluation"):
        with pytest.raises(ValueError, match="gold or evaluation"):
            arms.ordinary(None, [{"paper_id": "p", key: {}}], 1)


def test_ordinary_arm_keeps_the_samples_as_generated():
    tok = lambda text, add_special_tokens=False: {"input_ids": text.split()}       # noqa: E731
    paper = {"paper_id": "p", "title": "T", "year": 1, "ordinary_samples": stored_samples(_samples(), 3)}
    import experimental.routes.arms as a
    orig = a.question_prompt
    a.question_prompt = lambda tokenizer, title, year: "q q q"
    try:
        c = arms.ordinary(tok, [paper], 3)["p"]["candidates"]
    finally:
        a.question_prompt = orig
    assert [x["finish_reason"] for x in c] == ["stop", "stop", "length"]
    assert [x["new_tokens"] for x in c] == [8, 5, 96] and c[0]["prompt_tokens"] == 3 and c[2]["sample_index"] == 2


def test_rotations_put_each_option_in_different_positions():
    rs = choice.rotations(8, 4)
    assert len(rs) == 4 and len({r.index(0) for r in rs}) == 4 and all(sorted(r) == list(range(8)) for r in rs)
    assert choice.rotations(2, 2) == [[0, 1], [1, 0]]


class _Read:
    def __init__(self, probs):
        self.probs, self.chosen, self.mass = probs, max(probs, key=probs.get), 1.0


def _patch(monkeypatch, judge):
    monkeypatch.setattr(choice, "letter_readout_batch",
                        lambda model, tok, prompts, letters, batch_size=8, top_k=0: [judge(p, letters) for p in prompts])
    monkeypatch.setattr(choice, "render_chat", lambda tok, msgs: msgs[0]["content"])


TOK = lambda text, add_special_tokens=False: {"input_ids": text.split()}            # noqa: E731
TEMPLATE = "{title} {year}\n{options}\n{letters}"


def test_choose_maps_letters_back_to_options(monkeypatch):
    def judge(p, letters):                    # the option written "X. Right" gets the probability, wherever it is shown
        hit = [l for l in p.splitlines() if "X. Right" in l][0][1]
        return _Read({L: (0.9 if L == hit else 0.1 / (len(letters) - 1)) for L in letters})

    _patch(monkeypatch, judge)
    items = [{"item_id": "i", "title": "T", "year": 1, "options": [["Y. Wrong"], ["X. Right"], ["Z. Other"]]}]
    out = choice.choose(None, TOK, TEMPLATE, items, 3, 4, 11)
    assert out[0]["chosen"] == 1 and out[0]["order_choices"] == [1, 1, 1] and abs(sum(out[0]["probs"]) - 1) < 1e-9
    assert not out[0]["tie"] and sorted(o.index(1) for o in out[0]["orders"]) == [0, 1, 2]


def test_a_letter_bias_does_not_pick_the_first_listed_option(monkeypatch):
    """Codex's counterexample: a judge that always answers A must not choose the stored first option (gold) everywhere."""
    _patch(monkeypatch, lambda p, letters: _Read({L: (1.0 if L == "A" else 0.0) for L in letters}))
    items = [{"item_id": f"p{i}", "title": "T", "year": 1, "options": [[f"G{i}. Gold"]] + [[f"O{k}. Own"] for k in range(7)]}
             for i in range(200)]
    out = choice.choose(None, TOK, TEMPLATE, items, 4, 64, 11)
    share_first = sum(o["chosen"] == 0 for o in out) / len(out)
    assert share_first < 0.3 and all(o["tie"] for o in out)          # 4 options tie at 0.25; 1/8 expected, never all


def test_orders_are_seeded_and_cover_positions():
    a = choice.orders_for("x", 8, 4, 11)
    assert a == choice.orders_for("x", 8, 4, 11) and a != choice.orders_for("y", 8, 4, 11)
    assert all(sorted(o) == list(range(8)) for o in a) and len({o.index(0) for o in a}) == 4


def test_look_alike_options_are_left_out():
    long = "; ".join(f"Person{k} Name" for k in range(9))
    answers = [{"text": long + "; Extra One", "finish_reason": None, "count": 2},
               {"text": long + "; Extra Two", "finish_reason": None, "count": 1},
               {"text": "Cy Brown", "finish_reason": None, "count": 1}]
    item = choice_items({"paper_id": "p", "title": "T", "year": 1}, "starts", answers, 8)
    assert item["answer_index"] == [0, 2] and item["item_id"] == "p|starts"
    assert choice_items({"paper_id": "p", "title": "T", "year": 1}, "starts", answers[:2], 8) is None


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
    assert m["true"] == {("Ann Smith", 0)} and m["strict"] == set() and m["h"] == 1
    paper = {"paper_id": "p", "field": "f", "citation_bin": "0-2", "block_id": 1}
    pool = [{"paper_id": f"d{i}", "field": "f", "citation_bin": "0-2", "block_id": i % 2} for i in range(6)] + \
           [{"paper_id": "p", "field": "f", "citation_bin": "0-2", "block_id": 1},
            {"paper_id": "x", "field": "g", "citation_bin": "0-2", "block_id": 0}]
    main = donors_of(paper, pool, 5, 11, True)
    assert len(main) == 3 and all(d["block_id"] != 1 and d["paper_id"] != "p" and d["field"] == "f" for d in main)
    assert len(donors_of(paper, pool, 5, 11, False)) == 5
    assert donors_of(paper, pool, 5, 11, True) == main                 # seeded


def test_a_duplicated_true_author_counts_once_per_copy():
    """Gemini audit SC-1: a true list with the same string twice; each copy is one true author, as in the panel's M."""
    from experimental.routes.endpoints import pool_true
    twins = ["Wei Wang", "Wei Wang", "Bo Li"]
    m = matched(twins, "Wei Wang; W. Wang")                             # the second copy at level 4: not strict
    assert (len(m["true"]), len(m["strict"]), m["h"]) == (2, 1, 0)
    assert len(matched(twins, "Wei Wang")["true"]) == 1 and len(matched(twins, "Wei Wang; Wei Wang; Wei Wang")["true"]) == 2
    one, both = {"text": "Wei Wang", "finish_reason": "stop"}, {"text": "Wei Wang; Wei Wang", "finish_reason": "stop"}
    assert [len(pool_true(twins, c)[0]) for c in ([one, one], [one, both], [both, one])] == [1, 2, 2]
    assert len(matched(twins, "Wei Wang; Wei Wang")["true"] - matched(twins, "Wei Wang")["true"]) == 1      # one copy recovered
    both_strict = matched(twins, "Wei Wang; Wei Wang")                  # both copies at level 1: strict M is 2, not 1
    assert both_strict["strict"] == both_strict["true"] == {("Wei Wang", 0), ("Wei Wang", 1)}
    assert [len(pool_true(twins, c)[1]) for c in ([one, one], [one, both])] == [1, 2]


def test_a_true_author_written_ninth_is_not_visible():
    from experimental.routes.endpoints import visible_covered
    names = [f"Person{k} Name{k}" for k in range(8)] + ["Tom Rosenbaum"]
    answers = [{"text": "; ".join(names), "finish_reason": "stop"}, {"text": "Cy Brown", "finish_reason": "stop"}]
    choice = {"answer_index": [0, 1]}
    assert visible_covered(["T. Rosenbaum"], answers, choice) == 0          # shown: 8 names and "et al."
    answers[0]["text"] = "; ".join(["Tom Rosenbaum"] + names[:8])
    assert visible_covered(["T. Rosenbaum"], answers, choice) == 1


def test_an_unasked_choice_is_never_reported():
    """Codex's reproduction (2026-11-17): a 16-candidate pool with two answers and no choice question must not get a
    choice row returning the first answer."""
    from experimental.routes.endpoints import paper_rows
    paper = {"paper_id": "p", "citation_bin": "0-2", "block_id": 1, "field": "f", "greedy_text": "Zed Nobody",
             "greedy_finish": "stop", "gold": {"authors": ["Ann Smith"]}, "evaluation": {"history_samples": []}}
    cands = {"starts@16": [{"text": "Bob Wrong", "finish_reason": "stop", "prompt_tokens": 1, "new_tokens": 1,
                            "overhead_tokens": 0}, {"text": "Ann Smith", "finish_reason": "stop", "prompt_tokens": 1,
                                                    "new_tokens": 1, "overhead_tokens": 0}]}
    answers = {"starts@16": [{"answer": 0, "text": "Bob Wrong", "finish_reason": "stop", "count": 1, "forward_sum": -9.0,
                              "forward_mean": -3.0},
                             {"answer": 1, "text": "Ann Smith", "finish_reason": "stop", "count": 1, "forward_sum": -2.0,
                              "forward_mean": -1.0}]}
    rows = paper_rows(paper, cands, answers, {}, [], 5, 11, {"starts@16": False})
    assert {r["selector"] for r in rows} == {"count", "forward_sum", "forward_mean"}
    assert all(r["visible_covered"] is None for r in rows)
    fs = next(r for r in rows if r["selector"] == "forward_sum")
    assert fs["m"] == 1 and fs["recovered"] == 1 and fs["lost_ids"] == 0
