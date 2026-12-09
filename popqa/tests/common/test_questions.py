"""The question reader on the real copied files (the exact bytes the GPU runs read): the counts, ids and fields the
design states (docs/designdoc.md "The questions"; dataset_facts.md), one known row per source read field by field.
The refusals on broken copies: test_questions_refused.py."""

import csv
import json

from pathlib import Path

import pytest

from popqa.common.questions import (DISAMB, ENTITYQA, FILES, METHOD_FIELDS, POPQA, QUESTION_FIELDS, QuestionsError,
                                    WITQA, load_questions, method_view, texts)


REAL_INPUTS = Path(__file__).resolve().parents[2] / "data" / "inputs"      # popqa/data/inputs/, read only


@pytest.fixture(scope="module")
def questions():
    return load_questions(REAL_INPUTS)


def by_qid(questions):
    return {q["qid"]: q for q in questions}


# ── the real files ────────────────────────────────────────────────────────────────────────────────────────────────

def test_counts_per_source_and_in_all(questions):
    counts = {s: sum(1 for q in questions if q["source"] == s) for s in (POPQA, DISAMB, ENTITYQA, WITQA)}
    assert counts == {POPQA: 14_267, DISAMB: 460, ENTITYQA: 2_882, WITQA: 2_256}
    assert len(questions) == 19_865


def test_every_row_has_exactly_the_fields_and_unique_qids(questions):
    assert all(tuple(q) == QUESTION_FIELDS for q in questions)
    assert len({q["qid"] for q in questions}) == len(questions)


def test_distinct_texts_cover_every_question_once(questions):
    ts = texts(questions)
    assert len(ts) == 18_647                                 # 19,865 questions, 1,218 repeated texts (designdoc)
    assert sorted(q for t in ts for q in t["qids"]) == sorted(q["qid"] for q in questions)
    q = by_qid(questions)
    assert all(q[qid]["question"] == t["question"] for t in ts for qid in t["qids"])
    assert all(t["text_id"] == t["qids"][0] for t in ts)
    assert all(set(t) == {"text_id", "question", "relation", "qids"} for t in ts)


def test_a_repeated_text_is_asked_once():
    """PopQA's "Pilot" screenwriter question is asked 40 times in the file (dataset_facts.md section 4)."""
    ts = texts(load_questions(REAL_INPUTS))
    pilot = [t for t in ts if t["question"] == "Who was the screenwriter for Pilot?"]
    assert len(pilot) == 1 and len(pilot[0]["qids"]) == 40


def test_popqa_row_read_field_by_field(questions, real_inputs):
    with open(real_inputs / FILES[POPQA], newline="", encoding="utf-8") as f:
        first = next(csv.DictReader(f, delimiter="\t"))
    q = by_qid(questions)[f"popqa:{first['id']}"]
    assert q == {"qid": f"popqa:{first['id']}", "source": POPQA, "question": first["question"], "relation": first["prop"],
                 "subject": first["subj"], "subject_key": first["s_uri"].rsplit("/", 1)[1], "s_pop": int(first["s_pop"]),
                 "answers": json.loads(first["possible_answers"])}
    assert q["subject"] in q["question"] and isinstance(q["s_pop"], int)


def test_a_known_popqa_row_with_several_gold_objects(questions):
    """The design's example: Poe's occupation holds other gold objects besides obj (dataset_facts.md section 5)."""
    poe = [q for q in questions if q["source"] == POPQA and q["question"] == "What is Edgar Allan Poe's occupation?"]
    assert len(poe) >= 1
    assert {"journalist", "poet", "playwright"} <= set(poe[0]["answers"])


def test_the_460_rewritten_rows_are_the_ones_whose_text_differs(questions, real_inputs):
    popqa = {q["qid"].split(":", 1)[1]: q for q in questions if q["source"] == POPQA}
    rewritten = [q for q in questions if q["source"] == DISAMB]
    assert all(q["question"] != popqa[q["qid"].split(":", 1)[1]]["question"] for q in rewritten)
    for q in rewritten:                                       # every field but the question and qid is PopQA's
        base = popqa[q["qid"].split(":", 1)[1]]
        assert {k: v for k, v in q.items() if k not in ("qid", "source", "question")} == \
               {k: v for k, v in base.items() if k not in ("qid", "source", "question")}
    finlay = [q for q in rewritten if q["question"] == "What is the occupation of John Finlay, the Canadian public figure?"]
    assert len(finlay) == 1 and "politician" in finlay[0]["answers"]
    with open(real_inputs / FILES[DISAMB], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unchanged = [r for r in rows if r["question"] == popqa[r["id"]]["question"]]
    assert len(unchanged) == 1_399 - 460 and all(f"popqa-disamb:{r['id']}" not in by_qid(questions) for r in unchanged)


def test_entityqa_row_read_field_by_field(questions):
    q = by_qid(questions)["entityqa:1"]
    assert q == {"qid": "entityqa:1", "source": ENTITYQA, "question": "Where did Claude Thomas Stanfield Moore die?",
                 "relation": "Place of death", "subject": "Claude Thomas Stanfield Moore", "subject_key": "Q2641020",
                 "s_pop": None, "answers": ["Nottingham"]}
    assert all(len(q["answers"]) == 1 for q in questions if q["source"] == ENTITYQA)


def test_witqa_row_read_field_by_field(questions):
    q = by_qid(questions)["witqa:1"]
    assert q == {"qid": "witqa:1", "source": WITQA, "question": "What is the capital of Tattnall County?",
                 "relation": "capital", "subject": "Tattnall County", "subject_key": "Q505310", "s_pop": None,
                 "answers": ["Reidsville, Georgia", "Reidsville"]}


def test_empty_gold_strings_are_kept_as_written_for_evaluate(questions):
    """26 WITQA rows hold an empty answer string beside non-empty ones (dataset_facts.md section 11); none in PopQA."""
    empty = [q for q in questions if "" in q["answers"]]
    assert len(empty) == 26 and {q["source"] for q in empty} == {WITQA}
    assert all(any(a.strip() for a in q["answers"]) for q in questions)


def test_unicode_escapes_are_parsed(questions):
    """WITQA cells write characters as \\u escapes: the reader parses the JSON, so no answer holds a literal "\\u"."""
    assert not any("\\u" in a for q in questions for a in q["answers"])
    assert any(any(ord(c) > 127 for c in a) for q in questions if q["source"] == WITQA for a in q["answers"])


def test_list_cells_of_test_tsv_hold_tabs_free_quoted_json(questions):
    """test.tsv's list cells are quoted with doubled quotes (a split on tabs would break them): every PopQA answer list
    parses and the most common case, 'United States of America' with its aliases, comes out whole."""
    usa = [q for q in questions if q["source"] == POPQA and "United States of America" in q["answers"]]
    assert usa and all("USA" in q["answers"] for q in usa)


def test_s_pop_only_for_popqa(questions):
    assert all(isinstance(q["s_pop"], int) for q in questions if q["source"] in (POPQA, DISAMB))
    assert all(q["s_pop"] is None for q in questions if q["source"] in (ENTITYQA, WITQA))
    assert sum(1 for q in questions if q["source"] == POPQA and q["s_pop"] < 100) == 1_399


def test_the_method_view_holds_no_answer(questions):
    for q in questions[:50] + questions[-50:]:
        v = method_view(q)
        assert tuple(v) == METHOD_FIELDS and "answers" not in v
        assert not any(a and a in json.dumps(list(v.values())) and a not in q["question"] for a in q["answers"] if len(a) > 3)


def test_subject_keys_are_wikidata_ids_in_every_source(questions):
    assert all(q["subject_key"].startswith("Q") and q["subject_key"][1:].isdigit() for q in questions)
