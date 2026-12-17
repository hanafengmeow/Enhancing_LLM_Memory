"""recognition/binary.py: scheme A (docs/discussions/codex/design/2026-12-16_name_selection_ab.md section 5): one
candidate per prompt, score = L_yes - L_no, label mass = exp(L_yes) + exp(L_no), the raw row per candidate. The log
probabilities are those of llm/continuation.py (tested there); here: the item order, the row, the score, the checks
made before any forward. Tiny random Qwen3, CPU."""

import math

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from shared_core.llm.chat import render_chat  # noqa: E402
from shared_core.llm.continuation import label_logps_batch  # noqa: E402
from shared_core.recognition import binary  # noqa: E402
from shared_core.recognition.schema import Candidate, Question  # noqa: E402

LABELS = {"yes": "Yes", "no": "No"}
MULTI = {"yes": "Yes, it is", "no": "No, it is not"}
SHARED_FIRST = {"yes": "Yes indeed", "no": "Yes not"}
COLUMNS = {"question_id", "candidate_id", "text", "prompt_sha256", "label_ids", "token_logps", "l_yes", "l_no",
           "score", "label_mass", "top_tokens"}


def _questions():
    """p1: "Ann Lee" and "A. Lee", two candidates kept apart; p2: a confirmed empty pool; p3: one candidate."""
    return [Question("p1", {"title": "A Study of Something", "year": 2015},
                     (Candidate("p1", 1, "Ann Lee", 0), Candidate("p1", 2, "A. Lee", 1))),
            Question("p2", {"title": "Nothing Here", "year": 2001}, ()),
            Question("p3", {"title": "Another Title", "year": 2019}, (Candidate("p3", 7, "Bo Chen", 0),))]


def _prompt(tokenizer, question, item):
    return render_chat(tokenizer, [{"role": "user", "content":
                                    f"Is {item['text']} one of the authors of '{question.fields['title']}' "
                                    f"({question.fields['year']})? Write only Yes or No."}])


@pytest.fixture()
def scored(tiny_model, tokenizer):
    questions = _questions()
    by_id = {q.question_id: q for q in questions}
    items = binary.items(questions)
    prompts = [_prompt(tokenizer, by_id[i["question_id"]], i) for i in items]
    return items, prompts


class _NoForward:
    """A model that must not be called: the checks refuse before any forward."""

    device = torch.device("cpu")

    def __call__(self, *a, **kw):
        raise AssertionError("the model was called before the checks")


# ── items ────────────────────────────────────────────────────────────────────

def test_items_in_question_order_then_place_order():
    assert binary.items(_questions()) == [
        {"question_id": "p1", "candidate_id": 1, "text": "Ann Lee"},
        {"question_id": "p1", "candidate_id": 2, "text": "A. Lee"},
        {"question_id": "p3", "candidate_id": 7, "text": "Bo Chen"}]
    assert binary.items([]) == [] and binary.items([_questions()[1]]) == []


# ── rows ─────────────────────────────────────────────────────────────────────

def test_row_columns_are_the_rows_keys():
    assert set(binary.ROW_COLUMNS) == COLUMNS


@pytest.mark.parametrize("labels", [LABELS, MULTI, SHARED_FIRST], ids=["one", "multi", "shared"])
def test_score_rows_one_row_per_item_with_score_and_mass(tiny_model, tokenizer, scored, labels):
    items, prompts = scored
    rows = binary.score_rows(tiny_model, tokenizer, prompts, items, labels, batch_size=2, top_k=3)
    reads = label_logps_batch(tiny_model, tokenizer, prompts, labels, batch_size=2, top_k=3)
    assert [(r["question_id"], r["candidate_id"], r["text"]) for r in rows] == \
        [(i["question_id"], i["candidate_id"], i["text"]) for i in items]
    for row, read in zip(rows, reads):
        assert set(row) == set(binary.ROW_COLUMNS)
        assert row["l_yes"] == pytest.approx(read["logp"]["yes"], abs=1e-6)
        assert row["l_no"] == pytest.approx(read["logp"]["no"], abs=1e-6)
        assert row["score"] == pytest.approx(row["l_yes"] - row["l_no"], abs=1e-9)
        assert row["label_mass"] == pytest.approx(math.exp(row["l_yes"]) + math.exp(row["l_no"]), rel=1e-9)
        assert row["label_ids"] == read["label_ids"] and row["prompt_sha256"] == read["prompt_sha256"]
        for name in labels:
            assert row["token_logps"][name] == pytest.approx(read["token_logps"][name], abs=1e-6)
        assert [t[0] for t in row["top_tokens"]] == [t[0] for t in read["top_tokens"]] and len(row["top_tokens"]) == 3
        assert all(isinstance(row[k], float) for k in ("l_yes", "l_no", "score", "label_mass"))
        assert 0 < row["label_mass"] <= 1 + 1e-6


def test_near_spellings_keep_their_own_scores(tiny_model, tokenizer, scored):
    """"Ann Lee" and "A. Lee" of one paper are two candidates: two rows, two prompts, two scores."""
    items, prompts = scored
    rows = binary.score_rows(tiny_model, tokenizer, prompts, items, LABELS, batch_size=3, top_k=0)
    s = binary.scores(rows)
    assert set(s) == {("p1", 1), ("p1", 2), ("p3", 7)}
    assert rows[0]["prompt_sha256"] != rows[1]["prompt_sha256"] and s[("p1", 1)] != s[("p1", 2)]
    assert s == {(r["question_id"], r["candidate_id"]): r["score"] for r in rows}


def test_scores_refuse_a_candidate_held_twice(tiny_model, tokenizer, scored):
    items, prompts = scored
    rows = binary.score_rows(tiny_model, tokenizer, prompts, items, LABELS, batch_size=3, top_k=0)
    with pytest.raises(ValueError):
        binary.scores([*rows, rows[0]])
    assert binary.scores([]) == {}


def test_batch_size_does_not_change_the_rows(tiny_model, tokenizer, scored):
    items, prompts = scored
    one = binary.score_rows(tiny_model, tokenizer, prompts, items, MULTI, batch_size=1, top_k=2)
    three = binary.score_rows(tiny_model, tokenizer, prompts, items, MULTI, batch_size=3, top_k=2)
    for a, b in zip(one, three):
        assert a["prompt_sha256"] == b["prompt_sha256"]
        assert a["score"] == pytest.approx(b["score"], abs=1e-5)
        assert a["label_mass"] == pytest.approx(b["label_mass"], rel=1e-4)


def test_no_items_give_no_rows(tiny_model, tokenizer):
    assert binary.score_rows(tiny_model, tokenizer, [], [], LABELS, batch_size=2, top_k=3) == []


# ── refusals before any forward ──────────────────────────────────────────────

@pytest.mark.parametrize("labels", [{"yes": "Yes", "no": "Yes"}, {"yes": "", "no": "No"},
                                    {"yes": "Yes", "no": "Yes indeed"}], ids=["equal", "empty", "prefix"])
def test_bad_labels_are_refused_before_the_model_runs(tokenizer, scored, labels):
    items, prompts = scored
    with pytest.raises(ValueError):
        binary.score_rows(_NoForward(), tokenizer, prompts, items, labels, batch_size=2, top_k=3)


def test_a_merging_prompt_is_refused_before_the_model_runs(tokenizer, scored):
    """The second prompt ends with a space, which the tokenizer merges with "Yes" (" Yes"): refused, not re-tokenized."""
    items, prompts = scored
    bad = [prompts[0], "Answer: ", prompts[2]]
    with pytest.raises(ValueError):
        binary.score_rows(_NoForward(), tokenizer, bad, items, LABELS, batch_size=2, top_k=3)


@pytest.mark.parametrize("labels", [{"yes": "Yes"}, {"yes": "Yes", "no": "No", "maybe": "Maybe"},
                                    {"true": "Yes", "no": "No"}], ids=["missing", "extra", "misnamed"])
def test_labels_must_be_exactly_yes_and_no(tokenizer, scored, labels):
    items, prompts = scored
    with pytest.raises(ValueError):
        binary.score_rows(_NoForward(), tokenizer, prompts, items, labels, batch_size=2, top_k=3)


def test_one_prompt_per_item(tokenizer, scored):
    items, prompts = scored
    with pytest.raises(ValueError):
        binary.score_rows(_NoForward(), tokenizer, prompts[:2], items, LABELS, batch_size=2, top_k=3)
