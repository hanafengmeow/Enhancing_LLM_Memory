"""The numbered question over a paper's options: the prompt file, which papers are asked and in which seeded orders,
the digits that begin a two-digit number, and, on the tiny model, the row of each question: the answer as written and
the raw read-out of its positions. Nothing is parsed or picked."""

import hashlib
from pathlib import Path

import pytest

from shared_core.authorship.questions.numbered import question_prompt, rotated, shifts
from shared_core.common.config import ConfigError
from shared_core.llm.batching import token_ids

from starts_choice.choose import questions
from starts_choice.choose.readout import digit_ids, next_tokens
from starts_choice.choose.results import QUESTION_COLUMNS

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
PROMPT = "mc_choose_lists_v2.txt"
ITEM_KEYS = ["paper_id", "order", "shift", "shown", "texts"]


def _options(paper_id, n):
    """The option rows of one paper with ``n`` options (the columns ``planned`` reads), numbered from 1."""
    return [{"paper_id": paper_id, "option": i, "text": f"Name{i} Of{paper_id}"} for i in range(1, n + 1)]


def test_the_prompt_file_is_the_experiment_s_own_and_a_missing_one_is_refused():
    assert questions.prompt_file(PROMPT) == FOLDER / "config" / "prompts" / PROMPT
    with pytest.raises(ConfigError, match="no prompt file .*config/prompts/nothing.txt"):
        questions.prompt_file("nothing.txt")


def test_the_prompt_is_gen_select_s_byte_for_byte():
    """One prompt, two folders: the numbered question asked here is the one gen-select's Step 3b asked."""
    theirs = FOLDER.parent / "gen_select" / "config" / "prompts" / PROMPT
    assert questions.prompt_file(PROMPT).read_bytes() == theirs.read_bytes()
    assert all(f"{{{field}}}" in theirs.read_text(encoding="utf-8") for field in ("title", "year", "options", "n"))


@pytest.mark.parametrize("n, digits", [(1, []), (9, []), (10, [1]), (19, [1]), (20, [1, 2]), (32, [1, 2, 3]),
                                       (99, [1, 2, 3, 4, 5, 6, 7, 8, 9])])
def test_the_digits_that_begin_a_two_digit_number(n, digits):
    """A question of 32 options has the numbers 10..32: a two-digit answer begins with 1, 2 or 3."""
    assert questions.leading_digits(n) == digits


def test_every_option_of_a_paper_is_shown_and_a_paper_with_one_option_is_not_asked():
    """The user, 2026-12-01: as many options as the paper has, all in one question. p1 has 3, p2 has 1 (not asked), p3
    has 12, p4 none; the papers are asked in the order given, not the order of the options' table."""
    options = {"p1": _options("p1", 3), "p2": _options("p2", 1), "p3": _options("p3", 12)}
    items = questions.planned(options, ["p3", "p1", "p2", "p4"], seed=11, n_orders=2, min_asked=2)
    assert [(it["paper_id"], it["order"], len(it["shown"])) for it in items] == [("p3", 0, 12), ("p3", 1, 12), ("p1", 0, 3), ("p1", 1, 3)]
    assert all(list(it) == ITEM_KEYS and sorted(it["shown"]) == list(range(1, len(it["shown"]) + 1)) for it in items)
    assert questions.planned({}, ["p1"], 11, 2, 2) == [] and questions.planned(options, ["p2"], 11, 2, 2) == []
    assert questions.planned(options, [], 11, 2, 2) == [] and questions.MIN_ASKED == 2


def test_the_orders_are_rotations_of_the_paper_s_seeded_base_order():
    """10 options in 3 orders: the base order is the options sorted by sha256("<seed>|<paper>|<option number>"), and
    order j shows it rotated by the shifts 0, 3, 6 ((j * 10) // 3): number i + 1 shows base option (i + shift) mod 10."""
    items = questions.planned({"p1": _options("p1", 10)}, ["p1"], seed=11, n_orders=3, min_asked=2)
    assert [(it["order"], it["shift"]) for it in items] == [(0, 0), (1, 3), (2, 6)] == list(enumerate(shifts(10, 3)))
    base = sorted(range(1, 11), key=lambda i: hashlib.sha256(f"11|p1|{i}".encode()).hexdigest())
    assert items[0]["shown"] == base and base != list(range(1, 11))
    for it in items:
        assert it["shown"] == rotated(base, it["shift"]) == base[it["shift"]:] + base[:it["shift"]]
        assert it["texts"] == [f"Name{i} Ofp1" for i in it["shown"]]           # the text of the option at each number
    assert items[0]["shown"][3] == items[1]["shown"][0] and items[0]["shown"][0] == items[1]["shown"][7]


def test_the_base_order_depends_on_the_seed_and_the_paper_only():
    first = lambda pid, rows, seed=11: questions.planned({pid: rows}, [pid], seed, 3, 2)[0]["shown"]      # noqa: E731
    rows = _options("p1", 10)
    assert first("p1", rows) == first("p1", list(reversed(rows)))                # not on the rows' order
    assert first("p1", rows, seed=12) != first("p1", rows) != first("p2", _options("p2", 10))


def test_never_more_orders_than_distinct_rotations():
    """2 options in 3 orders: the shifts (j * 2) // 3 are 0, 0, 1, so 2 questions; 3 options in 2 orders: shifts 0 and 1."""
    two = questions.planned({"p1": _options("p1", 2)}, ["p1"], 11, 3, 2)
    assert [(it["order"], it["shift"]) for it in two] == [(0, 0), (1, 1)] and two[1]["shown"] == two[0]["shown"][::-1]
    three = questions.planned({"p1": _options("p1", 3)}, ["p1"], 11, 2, 2)
    assert [(it["order"], it["shift"]) for it in three] == [(0, 0), (1, 1)]
    assert len(questions.planned({"p1": _options("p1", 3)}, ["p1"], 11, 1, 2)) == 1


# ── asking, on the tiny model ────────────────────────────────────────────────────────────────────────────────────────

PAPERS = {"a": {"title": "Student Team Learning", "year": 1984}, "b": {"title": "Attention Is All You Need", "year": 2017},
          "c": {"title": "Student Team Learning", "year": 1984}}


def _item(paper_id, n, order=0, shift=0):
    shown = rotated(list(range(1, n + 1)), shift)
    return {"paper_id": paper_id, "order": order, "shift": shift, "shown": shown,
            "texts": [f"Ann Lee{i}, Bo Park{i}" for i in shown]}


# questions of 3, 12, 20 and 3 options: a short prompt, a long one, the longest, and the short one in its second order
ITEMS = [_item("a", 3), _item("b", 12), _item("c", 20), _item("a", 3, order=1, shift=1)]


@pytest.fixture(scope="module")
def asked(tokenizer, tiny_model):
    return questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, ITEMS, max_new_tokens=3, batch_size=4, second_digits="leading", first_words=[])


def _prompt_ids(tokenizer, item):
    p = PAPERS[item["paper_id"]]
    return token_ids(tokenizer, question_prompt(tokenizer, questions.prompt_file(PROMPT), p["title"], p["year"], item["texts"]))


LOGPS = ("token_logps", "end_logp")              # log probabilities: equal within 1e-4 between two batchings


def _near(a: dict, b: dict) -> bool:
    """Two rows' token_logps and end_logp agree within 1e-4 (another batching pads the rows otherwise)."""
    return a["token_logps"] == pytest.approx(b["token_logps"], abs=1e-4) and \
        (a["end_logp"] is None) == (b["end_logp"] is None) and (a["end_logp"] is None or abs(a["end_logp"] - b["end_logp"]) < 1e-4)


def _close(a: dict, b: dict) -> bool:
    values = lambda r: r["digits"] + [r["end"]] + [t["logp"] for t in r["top"]]          # noqa: E731
    return [t["token_id"] for t in a["top"]] == [t["token_id"] for t in b["top"]] and \
        max(abs(x - y) for x, y in zip(values(a), values(b))) < 1e-4


def test_the_rows_come_back_in_the_items_order_with_the_columns_of_questions_jsonl(tokenizer, asked):
    """The questions are asked longest prompt first (here: the 20 options, then the 12), but the rows are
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
    again = next_tokens(tiny_model, tokenizer, [_prompt_ids(tokenizer, it) for it in ITEMS], batch_size=2, top=questions.TOP)
    for row, read in zip(asked, again):
        first = row["first"]
        assert list(first) == ["digits", "end", "top"] and len(first["digits"]) == 10 and len(first["top"]) == questions.TOP == 5
        if row["token_ids"]:                                                      # an answer that ends at once has no token
            assert first["top"][0]["token_id"] == row["token_ids"][0]             # the written answer begins with its best token
        assert _close(first, read)                                                # the position after the prompt, another pass
    assert any(row["token_ids"] for row in asked)                                 # else the check above checked nothing
    assert not _close(asked[0]["first"], asked[3]["first"])                       # the same options in another order: another prompt


def test_second_is_read_after_each_digit_that_begins_a_two_digit_number(tokenizer, tiny_model, asked):
    """3 options: no two-digit number, no ``second``. 12 options (10, 11, 12): after "1". 20 options: after "1" and "2"."""
    assert [list(row["second"]) for row in asked] == [[], ["1"], ["1", "2"], []] and asked[0]["second"] == {}
    digits = digit_ids(tokenizer)
    for i, d in ((1, 1), (2, 1), (2, 2)):
        row = _prompt_ids(tokenizer, ITEMS[i]) + [digits[d]]
        (read,) = next_tokens(tiny_model, tokenizer, [row], batch_size=1, top=questions.TOP)
        assert _close(asked[i]["second"][str(d)], read)
    assert not _close(asked[2]["second"]["1"], asked[2]["second"]["2"]) and not _close(asked[1]["second"]["1"], asked[1]["first"])


def test_the_batch_size_does_not_change_the_rows(tokenizer, tiny_model, asked):
    one = questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, ITEMS, max_new_tokens=3, batch_size=1, second_digits="leading", first_words=[])
    assert [(r["generated_text"], r["token_ids"], r["finish_reason"]) for r in one] == \
        [(r["generated_text"], r["token_ids"], r["finish_reason"]) for r in asked]
    for a, b in zip(one, asked):
        assert _close(a["first"], b["first"]) and list(a["second"]) == list(b["second"])
        assert all(_close(a["second"][d], b["second"][d]) for d in a["second"])
        assert all(a[k] == b[k] for k in QUESTION_COLUMNS if k not in ("first", "second", *LOGPS))
        assert _near(a, b)


def test_no_question_gives_no_row_and_the_token_limit_is_kept(tokenizer, tiny_model):
    assert questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, [], max_new_tokens=3, batch_size=4, second_digits="leading", first_words=[]) == []
    (row,) = questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, ITEMS[1:2], max_new_tokens=1, batch_size=4, second_digits="leading", first_words=[])
    assert row["n_tokens"] == 1 and list(row["second"]) == ["1"]


def test_second_digits_all_reads_the_position_after_every_digit(tokenizer, tiny_model, asked):
    """Code review Q15; the user, 2026-12-01. With "leading" nothing is read after "4" in a question of 32 options, so
    the probability that the answer "4" ends there is not known. "all" reads the position after each of 1..9 whatever
    the number of options; the digits "leading" reads give the same read-out, and nothing else of the row changes."""
    assert questions.digits_read(32, "leading") == [1, 2, 3] and questions.digits_read(3, "leading") == []
    assert questions.digits_read(32, "all") == questions.digits_read(3, "all") == list(range(1, 10))
    with pytest.raises(ValueError, match="second_digits is one of"):
        questions.digits_read(32, "every")
    rows = questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, ITEMS, max_new_tokens=3, batch_size=4,
                         second_digits="all", first_words=[])
    assert all(list(r["second"]) == [str(d) for d in range(1, 10)] for r in rows)
    digits = digit_ids(tokenizer)
    for i, d in ((0, 4), (2, 9)):                                  # after a digit that begins no number of the question
        (read,) = next_tokens(tiny_model, tokenizer, [_prompt_ids(tokenizer, ITEMS[i]) + [digits[d]]], batch_size=1, top=questions.TOP)
        assert _close(rows[i]["second"][str(d)], read)
    for a, b in zip(rows, asked):
        assert all(_close(a["second"][d], b["second"][d]) for d in b["second"]) and _close(a["first"], b["first"])
        assert all(a[k] == b[k] for k in QUESTION_COLUMNS if k not in ("first", "second", *LOGPS))
        assert _near(a, b)


@pytest.mark.parametrize("prompt, step, ok", [("mc_write_names.txt", "people", True), ("mc_choose_lists_v2.txt", "lists", True),
                                              ("mc_write_names.txt", "lists", False), ("mc_choose_lists_v2.txt", "people", False)])
def test_a_prompt_must_hold_its_question_s_placeholder(prompt, step, ok, tmp_path):
    """The numbered question puts its options at {options}, the names question at {names}: a prompt of the other
    question would show no option, so it is refused when the experiment file is read."""
    if ok:
        questions.check_prompt(questions.prompt_file(prompt), step)
    else:
        with pytest.raises(ConfigError, match=f"the question over a {step} run puts its options at"):
            questions.check_prompt(questions.prompt_file(prompt), step)
    both = tmp_path / "both.txt"
    both.write_text("{title} {year} {names} {options}", encoding="utf-8")
    with pytest.raises(ConfigError, match="holds"):
        questions.check_prompt(both, "people")


def test_each_name_stands_once_in_each_quarter_of_the_line_over_the_4_orders():
    """8 spellings, 4 orders: the shifts 0, 2, 4, 6 of the seeded base order, so each name stands at places 1-2, 3-4,
    5-6 and 7-8 once each over the 4 questions; the texts are the names in the order shown."""
    rows = [{"option": i, "text": f"Name{i} Surname"} for i in range(1, 9)]
    items = questions.planned({"p1": rows}, ["p1"], seed=42, n_orders=4, min_asked=1)
    assert [it["shift"] for it in items] == [0, 2, 4, 6]
    for option in range(1, 9):
        places = sorted(it["shown"].index(option) // 2 for it in items)           # the quarter it stands in
        assert places == [0, 1, 2, 3]
    assert all(it["texts"] == [f"Name{i} Surname" for i in it["shown"]] for it in items)


def test_the_least_options_a_paper_is_asked_with_is_the_options_step_s():
    """A lists run: one option leaves nothing to choose (2). A people run: one name is still a question (1: "none" or
    the name), in the one order one option has."""
    from starts_choice.choose.results import OPTION_STEPS
    assert OPTION_STEPS == {"lists": 2, "people": 1} and questions.MIN_ASKED == OPTION_STEPS["lists"]
    options = {"p1": _options("p1", 1), "p2": _options("p2", 2)}
    assert [it["paper_id"] for it in questions.planned(options, ["p1", "p2", "p3"], 11, 4, OPTION_STEPS["lists"])] == ["p2", "p2"]
    people = questions.planned(options, ["p1", "p2", "p3"], 11, 4, OPTION_STEPS["people"])
    assert [(it["paper_id"], it["order"], it["shown"]) for it in people[:1]] == [("p1", 0, [1])]
    assert [it["paper_id"] for it in people] == ["p1", "p2", "p2"]             # a paper without an option is never asked


def test_the_first_words_are_read_at_the_first_position_and_every_written_token_has_its_log_probability(tokenizer, tiny_model, asked):
    """The names question's rows: ``first.words`` holds the log p of "none" at the position the answer starts at; the
    rest of the row is the row without the word. ``token_logps`` has one value a written token."""
    rows = questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, ITEMS, max_new_tokens=3, batch_size=4,
                         second_digits="leading", first_words=["none"])
    none = token_ids(tokenizer, "none")
    assert len(none) == 1
    for row, plain, it in zip(rows, asked, ITEMS):
        assert list(row) == list(QUESTION_COLUMNS) and list(row["first"]) == ["digits", "end", "top", "words"]
        assert list(plain["first"]) == ["digits", "end", "top"] and all("words" not in r for r in row["second"].values())
        (read,) = next_tokens(tiny_model, tokenizer, [_prompt_ids(tokenizer, it)], batch_size=1, top=questions.TOP)
        assert list(row["first"]["words"]) == ["none"] and row["first"]["words"]["none"] < 0 and _close(row["first"], read)
        assert len(row["token_logps"]) == row["n_tokens"] and (row["end_logp"] is None) == (row["finish_reason"] == "length")
        assert all(row[k] == plain[k] for k in QUESTION_COLUMNS if k not in ("first", "second", *LOGPS)) and _near(row, plain)
    with pytest.raises(ValueError, match="the word 'not one token' is .* tokens in this tokenizer, not one"):
        questions.ask(tiny_model, tokenizer, questions.prompt_file(PROMPT), PAPERS, ITEMS[:1], max_new_tokens=3, batch_size=4,
                      second_digits="leading", first_words=["not one token"])
