"""The choice question without a model: option orders, the letter-to-option mapping, ties, and how an answer is shown."""

import pytest

from starts_choice.answer import choice


def test_rotations_put_each_option_in_different_positions():
    rs = choice.rotations(8, 4)
    assert len(rs) == 4 and len({r.index(0) for r in rs}) == 4 and all(sorted(r) == list(range(8)) for r in rs)
    assert choice.rotations(2, 2) == [[0, 1], [1, 0]]
    assert choice.rotations(2, 4) == [[0, 1], [1, 0]]                 # never more orders than options


def test_orders_are_seeded_and_cover_positions():
    a = choice.orders_for("x", 8, 4, 11)
    assert a == choice.orders_for("x", 8, 4, 11) and a != choice.orders_for("y", 8, 4, 11)
    assert all(sorted(o) == list(range(8)) for o in a) and len({o.index(0) for o in a}) == 4
    two = choice.orders_for("p|starts@8", 8, 2, 11)                   # the method's setting: 2 orders of up to 8 options
    assert len(two) == 2 and two[1] == two[0][4:] + two[0][:4]


def test_an_option_shows_initial_surname_capped_and_spelling_variants_share_a_key():
    assert choice.option_names("Ann Smith; Bo Jones") == ["A. Smith", "B. Jones"]
    assert choice.answer_key("Ann Smith; Bo Jones") == choice.answer_key("A. Smith; B. Jones") == ("smith_a", "jones_b")
    long = "; ".join(f"Person{k} Name{k}" for k in range(10))
    assert len(choice.option_names(long)) == 9 and choice.option_names(long)[-1] == "et al."
    assert choice.option_names("I cannot provide the authors of this paper.") == [] and choice.answer_key("") == ()


class _Read:
    def __init__(self, probs, mass=1.0):
        self.probs, self.chosen, self.mass = probs, max(probs, key=probs.get), mass
        self.token_probs = {f" {L}": p / 4 for L, p in probs.items()} | {L: 3 * p / 4 for L, p in probs.items()}


def _patch(monkeypatch, judge):
    monkeypatch.setattr(choice, "letter_readout_batch",
                        lambda model, tok, prompts, letters, batch_size=8, top_k=0: [judge(p, letters) for p in prompts])
    monkeypatch.setattr(choice, "render_chat", lambda tok, msgs: msgs[0]["content"])


TOK = lambda text, add_special_tokens=False: {"input_ids": text.split()}            # noqa: E731
TEMPLATE = "{title} {year}\n{options}\n{letters}"


def test_the_prompt_lists_the_options_under_letters(monkeypatch):
    monkeypatch.setattr(choice, "render_chat", lambda tok, msgs: msgs[0]["content"])
    p = choice.choice_prompt(None, TEMPLATE, "T", 1999, [["A. Smith", "B. Jones"], ["C. Brown"]])
    assert p == "T 1999\n(A) A. Smith, B. Jones\n(B) C. Brown\nA, B"


def test_choose_maps_letters_back_to_options(monkeypatch):
    def judge(p, letters):                    # the option written "X. Right" gets the probability, wherever it is shown
        hit = [l for l in p.splitlines() if "X. Right" in l][0][1]
        return _Read({L: (0.9 if L == hit else 0.1 / (len(letters) - 1)) for L in letters})

    _patch(monkeypatch, judge)
    items = [{"item_id": "i", "title": "T", "year": 1, "options": [["Y. Wrong"], ["X. Right"], ["Z. Other"]]}]
    out = choice.choose(None, TOK, TEMPLATE, items, 3, 4, 11)
    assert out[0]["chosen"] == 1 and out[0]["order_choices"] == [1, 1, 1] and abs(sum(out[0]["probs"]) - 1) < 1e-9
    assert not out[0]["tie"] and sorted(o.index(1) for o in out[0]["orders"]) == [0, 1, 2]
    assert out[0]["mass"] == [1.0, 1.0, 1.0] and out[0]["prompt_tokens"] > 0


def test_each_order_s_raw_read_out_is_kept(monkeypatch):
    """data.md: the step stores what it computes. Per order the letters' raw probabilities (before renormalising and
    averaging) and the letter tokens' own; the averaged ``probs`` can be recomputed from them, and the tune run's keys
    come first, in their places."""
    def judge(p, letters):                    # "X. Right" gets 0.6 wherever it is shown; the letters' mass is 0.8
        hit = [l for l in p.splitlines() if "X. Right" in l][0][1]
        return _Read({L: (0.6 if L == hit else 0.2 / (len(letters) - 1)) for L in letters}, mass=0.8)

    _patch(monkeypatch, judge)
    items = [{"item_id": "i", "title": "T", "year": 1, "options": [["Y. Wrong"], ["X. Right"], ["Z. Other"]]}]
    o = choice.choose(None, TOK, TEMPLATE, items, 2, 4, 11)[0]
    assert list(o) == ["probs", "orders", "order_choices", "mass", "prompt_tokens", "tie", "chosen", "order_probs", "order_token_probs"]
    assert len(o["order_probs"]) == len(o["orders"]) == 2
    for order, raw, tokens in zip(o["orders"], o["order_probs"], o["order_token_probs"]):
        assert raw[order.index(1)] == 0.6 and sorted(raw) == [0.1, 0.1, 0.6]              # entry j: the option orders[i][j]
        assert set(tokens) == {"A", "B", "C", " A", " B", " C"} and tokens["ABC"[order.index(1)]] == pytest.approx(0.45)
    again = [0.0, 0.0, 0.0]                   # probs from the raw read-outs: each order over its sum, back to the options, averaged
    for order, raw in zip(o["orders"], o["order_probs"]):
        for pos, opt in enumerate(order):
            again[opt] += raw[pos] / sum(raw) / len(o["orders"])
    assert again == pytest.approx(o["probs"]) and o["probs"][1] == pytest.approx(0.75) and o["mass"] == [0.8, 0.8]


def test_a_letter_bias_does_not_pick_the_first_listed_option(monkeypatch):
    """A judge that always answers A must not choose the stored first option (the most written answer) everywhere."""
    _patch(monkeypatch, lambda p, letters: _Read({L: (1.0 if L == "A" else 0.0) for L in letters}))
    items = [{"item_id": f"p{i}", "title": "T", "year": 1, "options": [[f"G{i}. First"]] + [[f"O{k}. Own"] for k in range(7)]}
             for i in range(200)]
    out = choice.choose(None, TOK, TEMPLATE, items, 4, 64, 11)
    share_first = sum(o["chosen"] == 0 for o in out) / len(out)
    assert share_first < 0.3 and all(o["tie"] for o in out)          # 4 options tie at 0.25; 1/8 expected, never all
    assert out == choice.choose(None, TOK, TEMPLATE, items, 4, 64, 11)       # the tie draw is seeded


def test_items_of_different_sizes_are_read_with_their_own_letters(monkeypatch):
    seen = []
    _patch(monkeypatch, lambda p, letters: seen.append(len(letters)) or _Read({L: 1 / len(letters) for L in letters}))
    items = [{"item_id": "a", "title": "T", "year": 1, "options": [["A. A"], ["B. B"]]},
             {"item_id": "b", "title": "T", "year": 1, "options": [["A. A"], ["B. B"], ["C. C"]]}]
    out = choice.choose(None, TOK, TEMPLATE, items, 2, 8, 11)
    assert sorted(seen) == [2, 2, 3, 3] and [len(o["probs"]) for o in out] == [2, 3]


def test_one_option_or_nine_are_refused(monkeypatch):
    _patch(monkeypatch, lambda p, letters: _Read({L: 1.0 for L in letters}))
    for n in (1, 9):
        with pytest.raises(ValueError, match=f"{n} options"):
            choice.choose(None, TOK, TEMPLATE, [{"item_id": "i", "title": "T", "year": 1, "options": [[f"N{k}. X"] for k in range(n)]}], 2, 4, 11)
