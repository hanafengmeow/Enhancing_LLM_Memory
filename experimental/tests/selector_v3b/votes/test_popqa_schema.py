"""PopQA for transfer, schema and coverage only: the item is the question text, a window's question_id is that text's
id, and the qids of a text are kept apart from it."""

import copy

import pytest
from shared_core.recognition.schema import WINDOW_STATUSES

from experimental.selector_v3b import contract, sources
from experimental.selector_v3b.votes import popqa_schema


def pools() -> list[dict]:
    def options(*texts):
        return [{"option": i, "text": t, "normal": t.lower()} for i, t in enumerate(texts)]
    return [{"text_id": "q1", "qids": ["q1", "q7"], "question": "Where was Ann Lee born?",
             "options": options("Oslo", "Rome", "Lima")},
            {"text_id": "q2", "qids": ["q2"], "question": "Who wrote Tiny Book?",
             "options": options("Bob Kay", "Cy Poe")},
            {"text_id": "q3", "qids": ["q3"], "question": "What is Dee Roe's job?", "options": []}]


def windows() -> list[dict]:
    def row(tid, window, members, status, picked):
        return {"question_id": tid, "window": window, "members": members, "status": status, "picked": picked}
    return [row("q1", 0, [2, 0, 1], "valid", [1]), row("q1", 1, [0, 1, 2], "abstain", []),
            row("q1", 2, [1, 2, 0], "truncated", []), row("q2", 0, [1, 0], "invalid", [])]      # q2: window 1 missing


def test_the_schema_names_the_text_as_the_item_and_keeps_the_two_counts_apart():
    assert (popqa_schema.TASK, popqa_schema.ITEM_ID_FIELD, popqa_schema.WINDOW_ITEM_FIELD) == (
        "popqa", "text_id", "question_id")
    assert popqa_schema.QIDS_FIELD == "qids" and popqa_schema.PART == "transfer"
    assert popqa_schema.PART in contract.PARTS[popqa_schema.TASK]
    assert popqa_schema.expected_counts() == {"text_ids": 13068, "scoring_ids": 14267}


def test_the_text_count_is_the_inventorys_for_all_nine_complete_b_cells():
    cells = [c for c in sources.load_cells() if c["task"] == "popqa" and c["signal"] == "B"]
    assert len(cells) == 9 and {c["items_on_cards"] for c in cells} == {popqa_schema.expected_counts()["text_ids"]}


def test_coverage_counts_texts_qids_empty_pools_windows_and_statuses():
    got = popqa_schema.popqa_coverage(pools(), windows())
    assert got == {"texts": 3, "qids": 4, "texts_with_several_qids": 1, "texts_with_empty_pool": 1, "options": 5,
                   "texts_with_windows": 2, "texts_with_every_window": 1, "texts_with_missing_windows": 1,
                   "texts_without_windows": 0, "windows": 4, "windows_expected": 5,
                   "statuses": {**dict.fromkeys(WINDOW_STATUSES, 0), "valid": 1, "abstain": 1, "truncated": 1,
                                "invalid": 1}}
    assert list(got["statuses"]) == list(WINDOW_STATUSES)
    nothing = popqa_schema.popqa_coverage(pools(), [])
    assert (nothing["texts_with_windows"], nothing["texts_without_windows"], nothing["windows"]) == (0, 2, 0)


@pytest.mark.parametrize("change, error", [
    (lambda p, w: w[0].update(question_id="q7"), "not a text id"),          # q7 is a qid of q1, not a text id
    (lambda p, w: w[0].update(question_id="q9"), "not a text id"),
    (lambda p, w: w.append({**w[3], "question_id": "q3", "members": []}), "empty pool"),
    (lambda p, w: w.append(copy.deepcopy(w[0])), "twice"),
    (lambda p, w: w[0].update(window=3), "window"),
    (lambda p, w: w[0].update(members=[0, 1, 5]), "members"),
    (lambda p, w: w[0].update(status="fine"), "status"),
    (lambda p, w: p.append(copy.deepcopy(p[0])), "twice"),
    (lambda p, w: p[1].update(qids=["q2", "q7"]), "two texts"),
    (lambda p, w: p[1].update(qids=["q5", "q2"]), "first qid"),
    (lambda p, w: p[1].update(qids=[]), "first qid"),
    (lambda p, w: p[0]["options"][1].update(option=7), "place"),
    (lambda p, w: p[0]["options"][1].update(text="Oslo"), "text"),
])
def test_rows_that_do_not_fit_the_pools_are_refused(change, error):
    p, w = pools(), windows()
    change(p, w)
    with pytest.raises(contract.ContractError, match=error):
        popqa_schema.popqa_coverage(p, w)


def test_the_transfer_key_is_the_contracts_item_key_with_the_text_id():
    key = popqa_schema.transfer_key(pools()[0], split_version="popqa_transfer_v1", model="tiny-model",
                                    model_revision="rev0", k=8)
    assert tuple(key) == contract.ITEM_KEY
    assert key == {"task": "popqa", "split_version": "popqa_transfer_v1", "model": "tiny-model",
                   "model_revision": "rev0", "k": 8, "item_id": "q1"}
    assert popqa_schema.candidate_ids(pools()[0]) == [0, 1, 2] and popqa_schema.candidate_ids(pools()[2]) == []


def test_full_coverage_is_checked_against_the_two_pinned_counts():
    full = {"texts": 13068, "qids": 14267, "texts_with_missing_windows": 0, "texts_without_windows": 0}
    popqa_schema.check_full_coverage(full)
    for bad in ({**full, "texts": 13067}, {**full, "qids": 13068}, {**full, "texts_with_missing_windows": 2},
                {**full, "texts_without_windows": 1}):
        with pytest.raises(contract.ContractError):
            popqa_schema.check_full_coverage(bad)
