"""The questions of the experiment, read from the four copied files of popqa/data/inputs/ (docs/designdoc.md, "The
questions"; the facts of each file: docs/discussions/popqa/dataset_facts.md).

    test.tsv             PopQA (Mallen et al. 2023): every row, qid "popqa:<id>"
    DisambPopQA.csv      LongTailQA's PopQA part: only the 460 rows whose question text differs from PopQA's, qid
                         "popqa-disamb:<id>" (asked in addition to the originals, never instead)
    DisambEntityQA.csv   LongTailQA's EntityQuestions part: every row, qid "entityqa:<row>" (row = 1-based place in the file)
    DisambWITQA.csv      LongTailQA's WITQA part: every row, qid "witqa:<row>"

``load_questions`` gives one row per question: qid, source, question, relation, subject, subject_key, s_pop (null
where the file has none) and answers (the gold strings as written). A step that asks the model takes
``method_view`` (qid, source, question, relation) and nothing else; only evaluate reads the answers. ``texts`` gives the
distinct question texts, each asked once, and the qids each one answers.

Every check refuses (QuestionsError) instead of reading on: a file whose sha256 is not its manifest row's, a header
other than the file's known columns, a row count other than the file's, an id or qid twice, an answer list that does
not parse, is not a list of strings or has no non-empty string, a non-integer s_pop, an s_uri that is not a Wikidata entity URL, a DisambPopQA id that is not a
PopQA id or a DisambPopQA row whose columns other than the question differ from PopQA's row, a rewritten count other
than 460. Kept as written, for evaluate: empty answer strings beside non-empty ones (26 WITQA rows), the 3 PopQA rows
with an empty subject, repeated question texts with different answers.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

POPQA, DISAMB, ENTITYQA, WITQA = "popqa", "popqa-disamb", "entityqa", "witqa"
SOURCES = (POPQA, DISAMB, ENTITYQA, WITQA)
FILES = {POPQA: "test.tsv", DISAMB: "DisambPopQA.csv", ENTITYQA: "DisambEntityQA.csv", WITQA: "DisambWITQA.csv"}
MANIFEST = "manifest.csv"

POPQA_COLUMNS = ("id", "subj", "prop", "obj", "subj_id", "prop_id", "obj_id", "s_aliases", "o_aliases", "s_uri",
                 "o_uri", "s_wiki_title", "o_wiki_title", "s_pop", "o_pop", "question", "possible_answers")
ENTITYQA_COLUMNS = ("question", "answer", "subject", "wikidata_id", "wikipedia_title", "relation", "relation_name")
WITQA_COLUMNS = ("question", "possible_answers", "subject", "predicate", "object", "object_surfaceform", "triple",
                 "sub_pred", "subject_label", "predicate_label", "object_label")
# The rows each file holds (dataset_facts.md sections 1, 7, 10, 11); a file with another count is not the one counted.
ROWS = {POPQA: 14_267, DISAMB: 1_399, ENTITYQA: 2_882, WITQA: 2_256}
REWRITTEN = 460                       # DisambPopQA rows whose question differs from PopQA's (section 7)
WIKIDATA_PREFIX = "http://www.wikidata.org/entity/"         # PopQA's s_uri; subject_key keeps the Q id, as the other files

QUESTION_FIELDS = ("qid", "source", "question", "relation", "subject", "subject_key", "s_pop", "answers")
METHOD_FIELDS = ("qid", "source", "question", "relation")


class QuestionsError(ValueError):
    """An input file is not the file the design counted, or a row breaks a rule of the reader."""


def manifest(inputs: Path) -> dict[str, str]:
    """``{file: sha256}`` of inputs/manifest.csv."""
    with open(inputs / MANIFEST, newline="", encoding="utf-8") as f:
        return {r["file"]: r["sha256"] for r in csv.DictReader(f)}


def _read(inputs: Path, source: str, columns: tuple[str, ...], sha256: dict[str, str]) -> list[dict]:
    """The rows of one file, checked against its manifest sha256, its header (the set of ``columns``) and its count."""
    file = inputs / FILES[source]
    if FILES[source] not in sha256:
        raise QuestionsError(f"{FILES[source]} is not in {MANIFEST}")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != sha256[FILES[source]]:
        raise QuestionsError(f"{file}: sha256 {digest} is not the manifest's {sha256[FILES[source]]}")
    with open(file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t" if file.suffix == ".tsv" else ",")
        if sorted(reader.fieldnames or []) != sorted(columns):
            raise QuestionsError(f"{file}: columns {reader.fieldnames}, expected {list(columns)}")
        rows = list(reader)
    if len(rows) != ROWS[source]:
        raise QuestionsError(f"{file}: {len(rows)} rows, expected {ROWS[source]}")
    for i, r in enumerate(rows, 1):
        if None in r or any(v is None for v in r.values()):
            raise QuestionsError(f"{file}: row {i} has another number of cells than the header")
    return rows


def _answers(cell: str, where: str) -> list[str]:
    """A JSON list of strings stored in a cell, with at least one non-empty string."""
    try:
        out = json.loads(cell)
    except json.JSONDecodeError as e:
        raise QuestionsError(f"{where}: the answer list does not parse ({e})") from None
    if not isinstance(out, list) or not all(isinstance(a, str) for a in out):
        raise QuestionsError(f"{where}: the answer list is not a list of strings")
    if not any(a.strip() for a in out):
        raise QuestionsError(f"{where}: no non-empty answer string")
    return out


def _s_pop(cell: str, where: str) -> int:
    try:
        return int(cell)
    except ValueError:
        raise QuestionsError(f"{where}: s_pop {cell!r} is not an integer") from None


def _q_id(uri: str, where: str) -> str:
    """The Wikidata id of a PopQA ``s_uri`` (``http://www.wikidata.org/entity/Q5543720`` -> ``Q5543720``)."""
    if not uri.startswith(WIKIDATA_PREFIX) or not uri[len(WIKIDATA_PREFIX):].startswith("Q"):
        raise QuestionsError(f"{where}: s_uri {uri!r} is not a Wikidata entity URL")
    return uri[len(WIKIDATA_PREFIX):]


def _popqa_row(r: dict, qid: str, source: str) -> dict:
    return {"qid": qid, "source": source, "question": r["question"], "relation": r["prop"], "subject": r["subj"],
            "subject_key": _q_id(r["s_uri"], qid), "s_pop": _s_pop(r["s_pop"], qid), "answers": _answers(r["possible_answers"], qid)}


def load_questions(inputs: Path) -> list[dict]:
    """Every question of the four files (QUESTION_FIELDS), in the order PopQA, the rewritten DisambPopQA rows,
    EntityQA, WITQA, each in its file's order (module docstring)."""
    sha256 = manifest(inputs)
    popqa = _read(inputs, POPQA, POPQA_COLUMNS, sha256)
    disamb = _read(inputs, DISAMB, POPQA_COLUMNS, sha256)
    entity = _read(inputs, ENTITYQA, ENTITYQA_COLUMNS, sha256)
    witqa = _read(inputs, WITQA, WITQA_COLUMNS, sha256)
    out = [_popqa_row(r, f"{POPQA}:{r['id']}", POPQA) for r in popqa]
    by_id = {r["id"]: r for r in popqa}
    if len(by_id) != len(popqa):
        raise QuestionsError(f"{FILES[POPQA]}: an id is there twice")
    seen = set()
    for r in disamb:
        if r["id"] in seen:
            raise QuestionsError(f"{FILES[DISAMB]}: id {r['id']} is there twice")
        seen.add(r["id"])
        base = by_id.get(r["id"])
        if base is None:
            raise QuestionsError(f"{FILES[DISAMB]}: id {r['id']} is not a PopQA id")
        other = [k for k in POPQA_COLUMNS if k != "question" and r[k] != base[k]]
        if other:
            raise QuestionsError(f"{FILES[DISAMB]}: id {r['id']} differs from PopQA's row in {other}, not only in the question")
    rewritten = [r for r in disamb if r["question"] != by_id[r["id"]]["question"]]
    if len(rewritten) != REWRITTEN:
        raise QuestionsError(f"{FILES[DISAMB]}: {len(rewritten)} rewritten questions, expected {REWRITTEN}")
    out += [_popqa_row(r, f"{DISAMB}:{r['id']}", DISAMB) for r in rewritten]
    out += [{"qid": f"{ENTITYQA}:{i}", "source": ENTITYQA, "question": r["question"], "relation": r["relation_name"],
             "subject": r["subject"], "subject_key": r["wikidata_id"], "s_pop": None,
             "answers": _answers(json.dumps([r["answer"]]), f"{ENTITYQA}:{i}")}
            for i, r in enumerate(entity, 1)]
    out += [{"qid": f"{WITQA}:{i}", "source": WITQA, "question": r["question"], "relation": r["predicate_label"],
             "subject": r["subject_label"], "subject_key": r["subject"], "s_pop": None,
             "answers": _answers(r["possible_answers"], f"{WITQA}:{i}")}
            for i, r in enumerate(witqa, 1)]
    qids = [q["qid"] for q in out]
    if len(set(qids)) != len(qids):
        raise QuestionsError("a qid is there twice")
    for q in out:
        if not q["question"].strip():
            raise QuestionsError(f"{q['qid']}: empty question")
    return out


def method_view(question: dict) -> dict:
    """What a step that asks the model may see of a question: qid, source, the question text and its relation (the
    question's kind, which a few-shot prompt needs to leave out its own example), never the answers."""
    return {k: question[k] for k in METHOD_FIELDS}


def texts(questions: list[dict]) -> list[dict]:
    """The distinct question texts, each asked once (designdoc: identical prompts get one set of answers): ``{"text_id",
    "question", "relation", "qids"}`` in the order of their first question; ``text_id`` is the qid of that first
    question (its relation is that question's), and ``qids`` every question with exactly this text. Takes method views
    or full rows; returns no answers."""
    out: dict[str, dict] = {}
    for q in questions:
        t = out.setdefault(q["question"], {"text_id": q["qid"], "question": q["question"], "relation": q["relation"],
                                           "qids": []})
        t["qids"].append(q["qid"])
    return list(out.values())
