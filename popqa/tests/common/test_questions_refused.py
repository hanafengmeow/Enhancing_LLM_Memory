"""The question reader on broken copies of the real input files: each break must be refused (QuestionsError) before
anything is read on. Each test copies the real folder, breaks one thing and, past the sha256 check, refreshes the
manifest so the check under test is the one that fires."""

import csv
import hashlib

import pytest

from popqa.common.questions import DISAMB, ENTITYQA, FILES, POPQA, QuestionsError, WITQA, load_questions


# ── broken copies: each must be refused ───────────────────────────────────────────────────────────────────────────

def _rewrite_manifest(folder):
    """Refresh the manifest's sha256 for every file, so the test reaches the check after the sha256 one."""
    rows = list(csv.DictReader(open(folder / "manifest.csv", newline="", encoding="utf-8")))
    for r in rows:
        r["sha256"] = hashlib.sha256((folder / r["file"]).read_bytes()).hexdigest()
    with open(folder / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "sha256"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _edit_csv(path, delimiter, edit):
    """Rewrite a file through the csv module after ``edit(header, rows)`` changed it in place."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        header, rows = list(reader.fieldnames), list(reader)
    header = edit(header, rows) or header
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter=delimiter, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def test_refuses_a_changed_byte(inputs_copy):
    d = inputs_copy()
    data = bytearray((d / FILES[WITQA]).read_bytes())
    data[-5] = ord("x") if data[-5] != ord("x") else ord("y")
    (d / FILES[WITQA]).write_bytes(bytes(data))
    with pytest.raises(QuestionsError, match="sha256"):
        load_questions(d)


def test_refuses_a_file_missing_from_the_manifest(inputs_copy):
    d = inputs_copy()
    lines = (d / "manifest.csv").read_text(encoding="utf-8").splitlines()
    (d / "manifest.csv").write_text("\n".join(l for l in lines if not l.startswith(FILES[ENTITYQA])) + "\n", encoding="utf-8")
    with pytest.raises(QuestionsError, match="not in manifest"):
        load_questions(d)


def test_refuses_a_missing_column(inputs_copy):
    d = inputs_copy()
    _edit_csv(d / FILES[ENTITYQA], ",", lambda h, rows: [c for c in h if c != "wikidata_id"])
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="columns"):
        load_questions(d)


def test_refuses_a_missing_row(inputs_copy):
    d = inputs_copy()
    _edit_csv(d / FILES[WITQA], ",", lambda h, rows: rows.pop())
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="rows, expected"):
        load_questions(d)


def test_refuses_a_duplicate_popqa_id(inputs_copy):
    d = inputs_copy()

    def dup(h, rows):
        rows[1]["id"] = rows[0]["id"]
    _edit_csv(d / FILES[POPQA], "\t", dup)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="twice"):
        load_questions(d)


def test_refuses_an_unparsable_answer_list(inputs_copy):
    d = inputs_copy()

    def broken(h, rows):
        rows[3]["possible_answers"] = '["Reidsville", '
    _edit_csv(d / FILES[WITQA], ",", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="does not parse"):
        load_questions(d)


@pytest.mark.parametrize("cell,match", [('["", " "]', "no non-empty"), ('[]', "no non-empty"), ('{"a": 1}', "not a list"),
                                        ('["x", 3]', "not a list")])
def test_refuses_an_answer_list_without_usable_strings(inputs_copy, cell, match):
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["possible_answers"] = cell
    _edit_csv(d / FILES[WITQA], ",", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match=match):
        load_questions(d)


def test_refuses_an_empty_entityqa_answer(inputs_copy):
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["answer"] = "  "
    _edit_csv(d / FILES[ENTITYQA], ",", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="no non-empty"):
        load_questions(d)


def test_refuses_a_non_integer_s_pop(inputs_copy):
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["s_pop"] = "12.5"
    _edit_csv(d / FILES[POPQA], "\t", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="s_pop"):
        load_questions(d)


def test_refuses_a_disamb_row_that_differs_from_popqa_elsewhere(inputs_copy):
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["possible_answers"] = '["something else"]'
    _edit_csv(d / FILES[DISAMB], ",", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="not only in the question"):
        load_questions(d)


def test_refuses_an_s_uri_that_is_not_a_wikidata_url(inputs_copy):
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["s_uri"] = "Q5543720"
    _edit_csv(d / FILES[POPQA], "\t", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="Wikidata"):
        load_questions(d)


def test_refuses_a_disamb_id_that_is_not_a_popqa_id(inputs_copy):
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["id"] = "999999999"
    _edit_csv(d / FILES[DISAMB], ",", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="not a PopQA id"):
        load_questions(d)


def test_refuses_another_number_of_rewritten_rows(inputs_copy, real_inputs):
    d = inputs_copy()
    with open(real_inputs / FILES[POPQA], newline="", encoding="utf-8") as f:
        popqa = {r["id"]: r["question"] for r in csv.DictReader(f, delimiter="\t")}

    def undo_one(h, rows):
        r = next(r for r in rows if r["question"] != popqa[r["id"]])
        r["question"] = popqa[r["id"]]
    _edit_csv(d / FILES[DISAMB], ",", undo_one)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="rewritten"):
        load_questions(d)


def test_refuses_a_row_with_a_missing_cell(inputs_copy):
    d = inputs_copy()
    p = d / FILES[ENTITYQA]
    lines = p.read_text(encoding="utf-8").split("\n")
    lines[1] = lines[1].rsplit(",", 1)[0]                     # the first data row loses its last cell
    p.write_text("\n".join(lines), encoding="utf-8")
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="number of cells"):
        load_questions(d)


def test_refuses_an_empty_question(inputs_copy):
    """The one check of an empty question (prompt.open_messages has none: every question it gets comes from here)."""
    d = inputs_copy()

    def broken(h, rows):
        rows[0]["question"] = "   "
    _edit_csv(d / FILES[ENTITYQA], ",", broken)
    _rewrite_manifest(d)
    with pytest.raises(QuestionsError, match="empty question"):
        load_questions(d)
