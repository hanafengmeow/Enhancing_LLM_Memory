"""SHA-256 verified input loaders, pure method views, and deterministic limit selectors."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

from shared_core.common.config import ConfigError
from shared_core.common.files import read_jsonl, sha256_file, spaced_indexes

MANIFEST = "manifest.csv"
MANIFEST_COLUMNS = ("file", "source", "sha256")
PAPER_FILES = ("papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl")
MINYAN_SPLIT_FILE = "minyan_split.csv"
POPQA_FILE = "popqa_test.tsv"
AUTHOR_PREFIX = "Who is the author of "
AUTHOR_SUFFIX = "?"
WIKIDATA_PREFIX = "http://www.wikidata.org/entity/"
PAPER_REQUIRED_FIELDS = (
    "paper_id", "title", "year", "field", "citation_bin", "block_id",
    "group", "part", "question", "greedy_text", "greedy_finish", "gold",
)
POPQA_COLUMNS = (
    "id", "subj", "prop", "obj", "subj_id", "prop_id", "obj_id",
    "s_aliases", "o_aliases", "s_uri", "o_uri", "s_wiki_title", "o_wiki_title",
    "s_pop", "o_pop", "question", "possible_answers",
)
MINYAN_EXPECTED_COUNT, MINYAN_EXPECTED_TEST, MINYAN_EXPECTED_TUNE = 9_108, 6_374, 2_734
POPQA_EXPECTED_COUNT = 14_267


class InputDataError(ValueError):
    """An input file failed manifest, schema, count, or integrity validation."""


def _read_table(path: Path, columns: tuple[str, ...], delimiter: str = ",") -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if tuple(reader.fieldnames or ()) != columns:
            raise InputDataError(f"{path}: columns {reader.fieldnames}, expected {list(columns)}")
        rows = list(reader)
    for i, row in enumerate(rows, 1):
        if None in row or any(v is None for v in row.values()):
            raise InputDataError(f"{path}: row {i} has wrong column count")
    return rows


def verify_manifest(inputs_dir: Path, files: Iterable[str]) -> dict[str, str]:
    """Verify manifest.csv entries and SHA-256 digests for all requested files."""
    inputs_dir = Path(inputs_dir)
    manifest_path = inputs_dir / MANIFEST
    if not manifest_path.is_file():
        raise InputDataError(f"missing manifest file: {manifest_path}")

    entries: dict[str, tuple[str, str]] = {}
    for i, row in enumerate(_read_table(manifest_path, MANIFEST_COLUMNS), 1):
        name = row["file"].strip()
        if not name or name in entries:
            raise InputDataError(f"{manifest_path}: row {i} has invalid/duplicate file {name!r}")
        entries[name] = (row["source"].strip(), row["sha256"].strip())
    verified: dict[str, str] = {}
    for name in files:
        if name not in entries:
            raise InputDataError(f"{name!r} is not listed in {manifest_path}")
        source, expected_sha = entries[name]
        if not source or not expected_sha:
            raise InputDataError(f"{manifest_path}: empty source or sha256 for {name!r}")
        target = inputs_dir / name
        if not target.is_file():
            raise InputDataError(f"missing input file: {target}")
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise InputDataError(f"{target}: sha256 mismatch (actual {actual_sha}, manifest {expected_sha})")
        verified[name] = actual_sha
    return verified


def load_minyan_split(inputs_dir: Path) -> dict[str, str]:
    """Load and validate minyan_split.csv (9,108 unique IDs: 6,374 test, 2,734 tune)."""
    inputs_dir = Path(inputs_dir)
    verify_manifest(inputs_dir, (MINYAN_SPLIT_FILE,))
    path = inputs_dir / MINYAN_SPLIT_FILE
    out: dict[str, str] = {}
    for i, row in enumerate(_read_table(path, ("paper_id", "split")), 1):
        pid, split = row["paper_id"].strip(), row["split"].strip()
        if not pid or pid in out:
            raise InputDataError(f"{path}: row {i} has empty/duplicate paper_id {pid!r}")
        if split not in ("test", "tune"):
            raise InputDataError(f"{path}: invalid split {split!r} for {pid!r}")
        out[pid] = split
    n_test = sum(v == "test" for v in out.values())
    n_tune = sum(v == "tune" for v in out.values())
    if (len(out), n_test, n_tune) != (MINYAN_EXPECTED_COUNT, MINYAN_EXPECTED_TEST, MINYAN_EXPECTED_TUNE):
        raise InputDataError(
            f"{path}: got {len(out)} rows (test={n_test}, tune={n_tune}), "
            f"expected {MINYAN_EXPECTED_COUNT} (test={MINYAN_EXPECTED_TEST}, tune={MINYAN_EXPECTED_TUNE})"
        )
    return out


def load_papers(inputs_dir: Path, files: Iterable[str] = PAPER_FILES, *, require_minyan: bool = True) -> list[dict]:
    """Load verified paper JSONL files via read_jsonl (never splitlines)."""
    inputs_dir = Path(inputs_dir)
    file_list = tuple(files)
    if not file_list:
        raise InputDataError("load_papers requires at least one paper JSONL file")
    verify_manifest(inputs_dir, file_list)

    papers: list[dict] = []
    seen: set[str] = set()
    for name in file_list:
        path = inputs_dir / name
        for i, row in enumerate(read_jsonl(path), 1):
            if not isinstance(row, dict):
                raise InputDataError(f"{path}: row {i} is not a JSON object")
            missing = [k for k in PAPER_REQUIRED_FIELDS if k not in row]
            if missing:
                raise InputDataError(f"{path}: row {i} missing required field(s): {missing}")
            pid = row["paper_id"]
            if not isinstance(pid, str) or not pid.strip() or pid in seen:
                raise InputDataError(f"{path}: row {i} has empty/duplicate paper_id {pid!r}")
            seen.add(pid)
            authors = row["gold"].get("authors") if isinstance(row["gold"], dict) else None
            if not isinstance(authors, list) or not authors or not all(isinstance(a, str) and a.strip() for a in authors):
                raise InputDataError(f"{path}: row {i} ({pid}) must have non-empty gold.authors list")
            papers.append(dict(row))

    if require_minyan:
        splits = load_minyan_split(inputs_dir)
        if seen != set(splits):
            raise InputDataError(
                f"papers vs {MINYAN_SPLIT_FILE} mismatch: "
                f"{len(seen - set(splits))} only in papers, {len(set(splits) - seen)} only in split"
            )
        for row in papers:
            row["minyan_split"] = splits[row["paper_id"]]
    return papers


def paper_method_view(paper: dict) -> dict:
    """Return strictly non-privileged fields for paper prompt construction."""
    missing = [k for k in ("paper_id", "title", "year") if k not in paper]
    if missing:
        raise InputDataError(f"paper_method_view missing required key(s): {missing}")
    return {"item_id": paper["paper_id"], "paper_id": paper["paper_id"], "title": paper["title"], "year": paper["year"]}


def _parse_int(raw: str, field: str, where: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise InputDataError(f"{where}: non-integer {field} {raw!r}") from None


def _parse_possible_answers(raw: str, where: str) -> list[str]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InputDataError(f"{where}: invalid JSON in possible_answers ({exc})") from None
    if not isinstance(parsed, list) or not all(isinstance(a, str) for a in parsed):
        raise InputDataError(f"{where}: possible_answers must be a JSON list of strings")
    if not any(a.strip() for a in parsed):
        raise InputDataError(f"{where}: possible_answers has no non-empty string")
    return parsed


def load_popqa(inputs_dir: Path) -> list[dict]:
    """Load and validate popqa_test.tsv (14,267 rows, exact schema)."""
    inputs_dir = Path(inputs_dir)
    verify_manifest(inputs_dir, (POPQA_FILE,))
    path = inputs_dir / POPQA_FILE
    out: list[dict] = []
    seen_ids: set[int] = set()
    for i, row in enumerate(_read_table(path, POPQA_COLUMNS, delimiter="\t"), 1):
        where = f"{path}: row {i}"
        rid = _parse_int(row["id"], "id", where)
        if rid in seen_ids:
            raise InputDataError(f"{where}: duplicate id {rid}")
        seen_ids.add(rid)
        s_uri = row["s_uri"]
        if not s_uri.startswith(WIKIDATA_PREFIX) or len(s_uri) <= len(WIKIDATA_PREFIX):
            raise InputDataError(f"{where}: invalid Wikidata s_uri {s_uri!r}")
        out.append({
            "id": rid, "qid": f"popqa:{rid}", "question": row["question"],
            "prop": row["prop"], "subj": row["subj"],
            "subject_key": s_uri[len(WIKIDATA_PREFIX):],
            "s_pop": _parse_int(row["s_pop"], "s_pop", where),
            "possible_answers": _parse_possible_answers(row["possible_answers"], where),
        })
    if len(out) != POPQA_EXPECTED_COUNT:
        raise InputDataError(f"{path}: got {len(out)} rows, expected {POPQA_EXPECTED_COUNT}")
    return out


def is_surface_author_question(question: str) -> bool:
    """Check whether a question matches the surface author-question phrasing."""
    return question.startswith(AUTHOR_PREFIX) and question.endswith(AUTHOR_SUFFIX)


def extract_surface_work(question: str) -> str:
    """Extract work title from a surface author question without reading prop or subj."""
    if not is_surface_author_question(question):
        raise ValueError(f"question does not match surface author pattern: {question!r}")
    return question[len(AUTHOR_PREFIX):-1]


def popqa_texts(rows: list[dict], *, author_only: bool = False) -> list[dict]:
    """Deduplicate PopQA rows by question in first-appearance order."""
    by_q: dict[str, dict] = {}
    for row in rows:
        q = row["question"]
        if author_only and not is_surface_author_question(q):
            continue
        qid = row.get("qid") or f"popqa:{row['id']}"
        if q not in by_q:
            entry = {"item_id": qid, "text_id": qid, "question": q, "qids": [qid]}
            if author_only:
                entry["extracted_work"] = extract_surface_work(q)
            by_q[q] = entry
        else:
            by_q[q]["qids"].append(qid)
    return list(by_q.values())


def popqa_method_view(text_row: dict, *, author_only: bool = False) -> dict:
    """Return strictly non-privileged fields for PopQA prompt construction."""
    keys = ("item_id", "text_id", "question") + (("extracted_work",) if author_only else ())
    missing = [k for k in keys if k not in text_row]
    if missing:
        raise InputDataError(f"popqa_method_view missing required key(s): {missing}")
    return {k: text_row[k] for k in keys}


def select_limit(
    items: list[dict], limit: int | None, *, task: str, popqa_rows: list[dict] | None = None
) -> tuple[list[dict], str]:
    """Select a deterministic subset of items for smoke runs without leaking prop."""
    if limit is None:
        return list(items), "all"
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ConfigError(f"limit must be an integer >= 1 (got {limit!r})")
    if task in ("paper", "popqa_diag_author"):
        return [items[i] for i in spaced_indexes(len(items), limit)], "spaced"
    if task in ("popqa", "popqa_diag_full"):
        if popqa_rows is None:
            raise InputDataError(f"select_limit for task {task!r} requires popqa_rows")
        prop_by_qid = {r.get("qid") or f"popqa:{r['id']}": r["prop"] for r in popqa_rows}
        groups: dict[str, list[int]] = {}
        for idx, item in enumerate(items):
            tid = item["text_id"]
            if tid not in prop_by_qid:
                raise InputDataError(f"text_id {tid!r} missing from popqa_rows")
            groups.setdefault(prop_by_qid[tid], []).append(idx)
        target = min(limit, len(items))
        chosen: list[int] = []
        rel_keys = sorted(groups)
        for round_idx in range(max((len(v) for v in groups.values()), default=0)):
            for rel in rel_keys:
                if round_idx < len(groups[rel]) and len(chosen) < target:
                    chosen.append(groups[rel][round_idx])
            if len(chosen) == target:
                break
        return [items[i] for i in sorted(chosen)], "stratified_16_relations"
    raise ConfigError(f"unknown task {task!r}")
