"""The numbered question over a menu's lists: the prompt file, which menus are asked and in which seeded orders, the
digits that begin a two-digit number, and, on the tiny model, the row of each question: the answer as written and the
raw read-out of its positions. Nothing is parsed or picked."""

import hashlib
from pathlib import Path

import pytest

from shared_core.authorship.questions.numbered import question_prompt, rotated, shifts
from shared_core.common.config import ConfigError
from shared_core.llm.batching import token_ids

from starts_choice.answer import choice
from starts_choice.answer.generate import digit_ids, next_tokens
from starts_choice.answer.results import QUESTION_COLUMNS

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
PROMPT = "mc_choose_lists_v2.txt"
ITEM_KEYS = ["paper_id", "pool", "k", "order", "shift", "shown", "texts"]


def _lists(paper_id, pool, k, n):
    """The list rows of one menu with ``n`` distinct lists (the columns ``planned`` reads)."""
    return [{"paper_id": paper_id, "pool": pool, "k": k, "list_id": i, "option": f"Name{i} Of{paper_id}"} for i in range(n)]


def test_the_prompt_file_is_the_experiment_s_own_and_a_missing_one_is_refused():
    assert choice.prompt_file(PROMPT) == FOLDER / "config" / "prompts" / PROMPT
    with pytest.raises(ConfigError, match="no prompt file .*config/prompts/nothing.txt"):
        choice.prompt_file("nothing.txt")


def test_the_prompt_is_gen_select_s_byte_for_byte():
    """One prompt, two folders: the numbered question asked here is the one gen-select's Step 3b asked."""
    theirs = FOLDER.parent / "gen_select" / "config" / "prompts" / PROMPT
    assert choice.prompt_file(PROMPT).read_bytes() == theirs.read_bytes()
    assert all(f"{{{field}}}" in theirs.read_text(encoding="utf-8") for field in ("title", "year", "options", "n"))


@pytest.mark.parametrize("n, digits", [(1, []), (9, []), (10, [1]), (19, [1]), (20, [1, 2]), (32, [1, 2, 3]),
                                       (99, [1, 2, 3, 4, 5, 6, 7, 8, 9])])
def test_the_digits_that_begin_a_two_digit_number(n, digits):
    """A menu of 32 lists has the numbers 10..32: a two-digit answer begins with 1, 2 or 3."""
    assert choice.leading_digits(n) == digits


def test_a_menu_with_one_list_is_not_asked():
    rows = [*_lists("p1", "starts", 2, 1), *_lists("p1", "starts", 8, 3), *_lists("p2", "starts", 2, 2),
            *_lists("p2", "starts", 8, 1)]
    items = choice.planned(rows, seed=11, n_orders=2)
    assert [(it["paper_id"], it["k"], it["order"]) for it in items] == [("p1", 8, 0), ("p1", 8, 1), ("p2", 2, 0), ("p2", 2, 1)]
    assert all(list(it) == ITEM_KEYS for it in items)
    assert choice.planned([], 11, 2) == [] and choice.planned(_lists("p1", "starts", 2, 1), 11, 2) == []
    assert choice.MIN_ASKED == 2 and choice.menu_id("p1", "starts", 8) == "p1|starts@8"


def test_the_orders_are_rotations_of_the_menu_s_seeded_base_order():
    """A menu of 10 lists in 3 orders: the base order is the lists sorted by sha256("<seed>|<menu id>|<list id>"), and
    order j shows it rotated by the shifts 0, 3, 6 ((j * 10) // 3): number i + 1 shows base list (i + shift) mod 10."""
    rows = _lists("p1", "starts", 16, 10)
    items = choice.planned(rows, seed=11, n_orders=3)
    assert [(it["order"], it["shift"]) for it in items] == [(0, 0), (1, 3), (2, 6)] == list(enumerate(shifts(10, 3)))
    base = sorted(range(10), key=lambda i: hashlib.sha256(f"11|p1|starts@16|{i}".encode()).hexdigest())
    assert items[0]["shown"] == base and base != list(range(10))
    for it in items:
        assert it["shown"] == rotated(base, it["shift"]) == base[it["shift"]:] + base[:it["shift"]]
        assert sorted(it["shown"]) == list(range(10))                          # every list once
        assert it["texts"] == [f"Name{i} Ofp1" for i in it["shown"]]           # the option of the list at each number
        assert (it["paper_id"], it["pool"], it["k"]) == ("p1", "starts", 16)
    assert items[0]["shown"][3] == items[1]["shown"][0] and items[0]["shown"][0] == items[1]["shown"][7]


def test_the_base_order_depends_on_the_seed_and_the_menu_only():
    first = lambda rows, seed=11: choice.planned(rows, seed, 3)[0]["shown"]             # noqa: E731
    rows = _lists("p1", "starts", 16, 10)
    assert first(rows) == first(list(reversed(rows))) == first(rows)                    # not on the rows' order, nor on the call
    assert first(rows, seed=12) != first(rows)
    others = [_lists("p2", "starts", 16, 10), _lists("p1", "ordinary", 16, 10), _lists("p1", "starts", 8, 10)]
    assert all(first(o) != first(rows) for o in others)                                 # another paper, pool or menu size
    assert len({tuple(first(o)) for o in [rows, *others]}) == 4


def test_never_more_orders_than_distinct_rotations():
    """2 lists in 3 orders: the shifts (j * 2) // 3 are 0, 0, 1, so 2 questions; 3 lists in 2 orders: shifts 0 and 1."""
    two = choice.planned(_lists("p1", "starts", 2, 2), 11, 3)
    assert [(it["order"], it["shift"]) for it in two] == [(0, 0), (1, 1)] and two[1]["shown"] == two[0]["shown"][::-1]
    three = choice.planned(_lists("p1", "starts", 4, 3), 11, 2)
    assert [(it["order"], it["shift"]) for it in three] == [(0, 0), (1, 1)]
    assert len(choice.planned(_lists("p1", "starts", 4, 3), 11, 1)) == 1


# ── asking, on the tiny model ────────────────────────────────────────────────────────────────────────────────────────

PAPERS = {"a": {"title": "Student Team Learning", "year": 1984}, "b": {"title": "Attention Is All You Need", "year": 2017}}


def _item(paper_id, k, n, order=0, shift=0):
    shown = rotated(list(range(n)), shift)
    return {"paper_id": paper_id, "pool": "starts", "k": k, "order": order, "shift": shift, "shown": shown,
            "texts": [f"Ann Lee{i}, Bo Park{i}" for i in shown]}


# menus of 3, 12, 20 and 3 lists: a short prompt, a long one, the longest, and the short one in its second order
ITEMS = [_item("a", 4, 3), _item("b", 16, 12), _item("a", 32, 20), _item("a", 4, 3, order=1, shift=1)]


@pytest.fixture(scope="module")
def asked(tokenizer, tiny_model):
    return choice.ask(tiny_model, tokenizer, choice.prompt_file(PROMPT), PAPERS, ITEMS, max_new_tokens=3, batch_size=4)


def _prompt_ids(tokenizer, item):
    p = PAPERS[item["paper_id"]]
    return token_ids(tokenizer, question_prompt(tokenizer, choice.prompt_file(PROMPT), p["title"], p["year"], item["texts"]))


def _close(a: dict, b: dict) -> bool:
    values = lambda r: r["digits"] + [r["end"]] + [t["logp"] for t in r["top"]]          # noqa: E731
    return [t["token_id"] for t in a["top"]] == [t["token_id"] for t in b["top"]] and \
        max(abs(x - y) for x, y in zip(values(a), values(b))) < 1e-4


def test_the_rows_come_back_in_the_items_order_with_the_columns_of_questions_jsonl(tokenizer, asked):
    """The questions are asked longest prompt first (here: the 20-list menu, then the 12-list one), but the rows are
    the items' rows in the items' order."""
    lengths = [len(_prompt_ids(tokenizer, it)) for it in ITEMS]
    assert lengths[2] > lengths[1] > lengths[0] and lengths[0] == lengths[3]      # so the asking order is not the items'
    assert len(asked) == 4
    for it, row, n in zip(ITEMS, asked, lengths):
        assert list(row) == list(QUESTION_COLUMNS)
        assert [row[k] for k in ITEM_KEYS[:-1]] == [it[k] for k in ITEM_KEYS[:-1]] and "texts" not in row
        assert row["n_options"] == len(it["shown"]) and row["prompt_tokens"] == n


def test_the_answer_is_recorded_as_written(tokenizer, asked):
    for row in asked:
        assert row["n_tokens"] == len(row["token_ids"]) <= 3 and row["finish_reason"] in ("stop", "length")
        assert row["generated_text"] == tokenizer.decode(row["token_ids"], skip_special_tokens=True)
        assert (row["finish_reason"] == "length") == (row["n_tokens"] == 3)
    assert not {"chosen", "number", "picked", "probs"} & set(asked[0])              # nothing parsed, nothing picked


def test_first_is_the_read_out_of_the_position_the_answer_starts_at(tokenizer, tiny_model, asked):
    again = next_tokens(tiny_model, tokenizer, [_prompt_ids(tokenizer, it) for it in ITEMS], batch_size=2, top=choice.TOP)
    for row, read in zip(asked, again):
        first = row["first"]
        assert list(first) == ["digits", "end", "top"] and len(first["digits"]) == 10 and len(first["top"]) == choice.TOP == 5
        if row["token_ids"]:                                                      # an answer that ends at once has no token
            assert first["top"][0]["token_id"] == row["token_ids"][0]             # the written answer begins with its best token
        assert _close(first, read)                                                # the position after the prompt, another pass
    assert any(row["token_ids"] for row in asked)                                 # else the check above checked nothing
    assert not _close(asked[0]["first"], asked[3]["first"])                       # the same menu in another order: another prompt


def test_second_is_read_after_each_digit_that_begins_a_two_digit_number(tokenizer, tiny_model, asked):
    """3 lists: no two-digit number, no ``second``. 12 lists (10, 11, 12): after "1". 20 lists: after "1" and "2"."""
    assert [list(row["second"]) for row in asked] == [[], ["1"], ["1", "2"], []] and asked[0]["second"] == {}
    digits = digit_ids(tokenizer)
    for i, d in ((1, 1), (2, 1), (2, 2)):
        row = _prompt_ids(tokenizer, ITEMS[i]) + [digits[d]]
        (read,) = next_tokens(tiny_model, tokenizer, [row], batch_size=1, top=choice.TOP)
        assert _close(asked[i]["second"][str(d)], read)
    assert not _close(asked[2]["second"]["1"], asked[2]["second"]["2"]) and not _close(asked[1]["second"]["1"], asked[1]["first"])


def test_the_batch_size_does_not_change_the_rows(tokenizer, tiny_model, asked):
    one = choice.ask(tiny_model, tokenizer, choice.prompt_file(PROMPT), PAPERS, ITEMS, max_new_tokens=3, batch_size=1)
    assert [(r["generated_text"], r["token_ids"], r["finish_reason"]) for r in one] == \
        [(r["generated_text"], r["token_ids"], r["finish_reason"]) for r in asked]
    for a, b in zip(one, asked):
        assert _close(a["first"], b["first"]) and list(a["second"]) == list(b["second"])
        assert all(_close(a["second"][d], b["second"][d]) for d in a["second"])
        assert all(a[k] == b[k] for k in QUESTION_COLUMNS if k not in ("first", "second"))


def test_no_question_gives_no_row_and_the_token_limit_is_kept(tokenizer, tiny_model):
    assert choice.ask(tiny_model, tokenizer, choice.prompt_file(PROMPT), PAPERS, [], max_new_tokens=3, batch_size=4) == []
    (row,) = choice.ask(tiny_model, tokenizer, choice.prompt_file(PROMPT), PAPERS, ITEMS[1:2], max_new_tokens=1, batch_size=4)
    assert row["n_tokens"] == 1 and list(row["second"]) == ["1"]
