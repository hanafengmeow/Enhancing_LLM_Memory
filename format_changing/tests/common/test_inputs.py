"""Tests for format_changing.common.inputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import sha256_file

from format_changing.common.inputs import (
    MANIFEST,
    MINYAN_SPLIT_FILE,
    PAPER_FILES,
    POPQA_FILE,
    InputDataError,
    extract_surface_work,
    is_surface_author_question,
    load_minyan_split,
    load_papers,
    load_popqa,
    paper_method_view,
    popqa_method_view,
    popqa_texts,
    select_limit,
    verify_manifest,
)


def _rewrite_manifest(inputs_dir: Path, filename: str) -> None:
    manifest = inputs_dir / MANIFEST
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["file"] == filename:
            r["sha256"] = sha256_file(inputs_dir / filename)
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "source", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def test_real_papers_and_minyan_split(real_inputs):
    papers = load_papers(real_inputs)
    assert len(papers) == 9_108
    assert sum(p["minyan_split"] == "test" for p in papers) == 6_374
    assert sum(p["minyan_split"] == "tune" for p in papers) == 2_734
    assert len({p["paper_id"] for p in papers}) == 9_108


def test_paper_method_view_excludes_privileged_keys(real_inputs):
    paper = load_papers(real_inputs)[0]
    view = paper_method_view(paper)
    assert set(view) == {"item_id", "paper_id", "title", "year"}
    assert view["item_id"] == view["paper_id"] == paper["paper_id"]
    for forbidden in ("gold", "field", "citation_bin", "group", "part", "block_id", "minyan_split"):
        assert forbidden not in view
    with pytest.raises(InputDataError, match="missing required key"):
        paper_method_view({"paper_id": "p1", "title": "T"})


def test_real_popqa_and_surface_author_subset(real_inputs):
    rows = load_popqa(real_inputs)
    assert len(rows) == 14_267
    assert all(r["qid"] == f"popqa:{r['id']}" for r in rows)
    assert all(r["subject_key"].startswith("Q") for r in rows)

    all_texts = popqa_texts(rows, author_only=False)
    assert len(all_texts) == 13_068
    assert sum(len(t["qids"]) for t in all_texts) == 14_267

    author_texts = popqa_texts(rows, author_only=True)
    assert len(author_texts) == 1_409
    assert sum(len(t["qids"]) for t in author_texts) == 1_514

    empty_work = [t for t in author_texts if t["text_id"] == "popqa:1703675"]
    assert len(empty_work) == 1
    assert empty_work[0]["question"] == "Who is the author of ?"
    assert empty_work[0]["extracted_work"] == ""

    assert set(popqa_method_view(all_texts[0])) == {"item_id", "text_id", "question"}
    assert set(popqa_method_view(author_texts[0], author_only=True)) == {
        "item_id", "text_id", "question", "extracted_work",
    }
    assert "prop" not in popqa_method_view(all_texts[0])


def test_surface_author_helpers():
    assert is_surface_author_question("Who is the author of Moby-Dick?")
    assert extract_surface_work("Who is the author of Moby-Dick?") == "Moby-Dick"
    assert extract_surface_work("Who is the author of ?") == ""
    assert not is_surface_author_question("Where was Ada born?")
    with pytest.raises(ValueError, match="surface author"):
        extract_surface_work("Where was Ada born?")


def test_select_limit_popqa_stratified_and_pure(real_inputs):
    rows = load_popqa(real_inputs)
    texts = popqa_texts(rows, author_only=False)
    pure_texts = [popqa_method_view(t) for t in texts]
    selected, mode = select_limit(pure_texts, 200, task="popqa", popqa_rows=rows)
    assert mode == "stratified_16_relations"
    assert len(selected) == 200
    assert all(set(item) == {"item_id", "text_id", "question"} for item in selected)
    assert all("prop" not in item for item in selected)

    prop_by_qid = {r["qid"]: r["prop"] for r in rows}
    assert len({prop_by_qid[item["text_id"]] for item in selected}) == 16

    pos = {item["text_id"]: i for i, item in enumerate(pure_texts)}
    assert [pos[item["text_id"]] for item in selected] == sorted(pos[item["text_id"]] for item in selected)

    selected_diag, diag_mode = select_limit(pure_texts, 32, task="popqa_diag_full", popqa_rows=rows)
    assert diag_mode == "stratified_16_relations"
    assert len(selected_diag) == 32
    assert len({prop_by_qid[item["text_id"]] for item in selected_diag}) == 16


def test_select_limit_paper_and_errors(real_inputs):
    papers = [paper_method_view(p) for p in load_papers(real_inputs)]
    chosen, mode = select_limit(papers, 5, task="paper")
    assert mode == "spaced"
    assert len(chosen) == 5
    assert chosen[0]["paper_id"] == papers[0]["paper_id"]
    assert chosen[-1]["paper_id"] == papers[-1]["paper_id"]

    full, full_mode = select_limit(papers, None, task="paper")
    assert full_mode == "all"
    assert len(full) == len(papers)

    with pytest.raises(ConfigError, match="limit"):
        select_limit(papers, 0, task="paper")
    with pytest.raises(ConfigError, match="limit"):
        select_limit(papers, True, task="paper")
    with pytest.raises(InputDataError, match="requires popqa_rows"):
        select_limit([], 5, task="popqa", popqa_rows=None)
    with pytest.raises(ConfigError, match="unknown task"):
        select_limit(papers, 2, task="bogus")


def test_verify_manifest_rejects_sha_mismatch(inputs_copy):
    d = inputs_copy()
    p = d / MINYAN_SPLIT_FILE
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(InputDataError, match="sha256 mismatch"):
        verify_manifest(d, (MINYAN_SPLIT_FILE,))


def test_verify_manifest_rejects_missing_manifest_and_empty_source(inputs_copy):
    d = inputs_copy()
    manifest = d / MANIFEST
    text = manifest.read_text(encoding="utf-8").replace(
        "popqa/data/inputs/test.tsv", ""
    )
    manifest.write_text(text, encoding="utf-8")
    with pytest.raises(InputDataError, match="empty source"):
        verify_manifest(d, (POPQA_FILE,))

    manifest.unlink()
    with pytest.raises(InputDataError, match="missing manifest"):
        verify_manifest(d, (POPQA_FILE,))


def test_load_papers_rejects_duplicate_id_and_missing_field(inputs_copy):
    d = inputs_copy()
    p = d / PAPER_FILES[0]
    lines = [ln for ln in p.read_text(encoding="utf-8").split("\n") if ln.strip()]
    p.write_text("\n".join([lines[0], lines[0]] + lines[2:]) + "\n", encoding="utf-8")
    _rewrite_manifest(d, PAPER_FILES[0])
    with pytest.raises(InputDataError, match="duplicate paper_id"):
        load_papers(d, require_minyan=False)

    obj = json.loads(lines[0])
    del obj["title"]
    p.write_text(json.dumps(obj) + "\n", encoding="utf-8")
    _rewrite_manifest(d, PAPER_FILES[0])
    with pytest.raises(InputDataError, match="missing required field"):
        load_papers(d, files=(PAPER_FILES[0],), require_minyan=False)


def test_load_minyan_split_rejects_bad_counts(inputs_copy):
    d = inputs_copy()
    p = d / MINYAN_SPLIT_FILE
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    _rewrite_manifest(d, MINYAN_SPLIT_FILE)
    with pytest.raises(InputDataError, match="expected 9108"):
        load_minyan_split(d)


def test_load_popqa_rejects_duplicate_id_and_bad_answers(inputs_copy):
    d = inputs_copy()
    p = d / POPQA_FILE
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    rows[2][0] = rows[1][0]
    with open(p, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    _rewrite_manifest(d, POPQA_FILE)
    with pytest.raises(InputDataError, match="duplicate id"):
        load_popqa(d)

    rows[2][0] = "999999999"
    rows[2][-1] = "not-json"
    with open(p, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    _rewrite_manifest(d, POPQA_FILE)
    with pytest.raises(InputDataError, match="invalid JSON"):
        load_popqa(d)
