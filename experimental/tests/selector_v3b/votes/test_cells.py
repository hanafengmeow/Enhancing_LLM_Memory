"""Stage B2, the cells and their files: only the three complete Paper B cells are usable, and a shard is read from
its pinned files without its test-part papers."""

import gzip
import hashlib
import json

import pytest

from experimental.selector_v3b import contract, fixtures, sources
from experimental.selector_v3b.votes import cells, synthetic, tables

SETTINGS = sources.load_config()["b2"]
SHORT, LONG, paper_row = synthetic.SHORT, synthetic.LONG, synthetic.paper_row


def window_rows(paper: dict, k: int, reply_of) -> list[dict]:
    return synthetic.window_rows(paper, k, reply_of, SETTINGS)


def picker(*order: str):
    return synthetic.picker(SETTINGS["empty_reply"], *order)


def basic():
    return synthetic.basic(SETTINGS)


@pytest.mark.parametrize("model, k", [("llama-3.3-70b", 8), ("qwen2.5-72b", 8), ("qwen2.5-72b", 16)])
def test_the_three_complete_paper_b_cells_are_usable(model, k):
    cell = cells.require_paper_b_cell(model, k)
    assert (cell["task"], cell["signal"], cell["model"], cell["K"]) == ("starts_choice", "B", model, k)


@pytest.mark.parametrize("model, k", [("qwen3-32b", 8), ("qwen3-32b", 16), ("qwen3-32b", 32), ("qwen2.5-72b", 32),
                                      ("llama-3.3-70b", 16), ("llama-3.3-70b", 32), ("tiny-model", 8)])
def test_every_other_paper_b_cell_is_unavailable(model, k):
    with pytest.raises(sources.UnavailableCell):
        cells.require_paper_b_cell(model, k)


def _write_shard(folder, papers: list[dict], windows: list[dict]) -> dict:
    folder.mkdir(parents=True)
    entries = {}
    for name, rows in (("papers.jsonl.gz", papers), ("windows.jsonl.gz", windows)):
        with gzip.open(folder / name, "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        data = (folder / name).read_bytes()
        rel = str((folder / name).relative_to(folder.parents[5]))
        entries[("inventory", rel)] = (len(data), hashlib.sha256(data).hexdigest())
    return entries


def _cell_on_disk(tmp_path, monkeypatch, extra_window: dict | None = None, extra_paper: dict | None = None):
    monkeypatch.setenv("SELECTOR_V3_INVENTORY", str(tmp_path))
    cell = {"task": "starts_choice", "run_prefix": "2026-01-01_tiny-model_comparative-k8-v2", "expected_shards": 2}
    base = tmp_path / "paper_b" / "starts_choice" / "data" / "runs" / "recognize"
    kept, held_out = paper_row("p-basic", SHORT), paper_row("p-test", SHORT[:3])
    papers = [kept, held_out, paper_row("p-empty", [])] + ([extra_paper] if extra_paper else [])
    windows = window_rows(kept, 8, picker("Ann Lee")) + window_rows(held_out, 8, picker("Bob Kay"))
    windows += [extra_window] if extra_window else []
    evidence = _write_shard(base / f"{cell['run_prefix']}-s1of2", papers, windows)
    evidence.update(_write_shard(base / f"{cell['run_prefix']}-s2of2", [], []))
    return cell, evidence


def test_a_shard_is_read_from_its_pinned_files_without_its_test_papers(tmp_path, monkeypatch):
    cell, evidence = _cell_on_disk(tmp_path, monkeypatch)
    got = cells.read_cell_shard(cell, 1, evidence, fixtures.split())
    assert sorted(got["papers"]) == ["p-basic", "p-empty"] and "p-test" not in got["windows"]
    assert len(got["windows"]["p-basic"]) == 6 and got["windows"]["p-empty"] == []
    assert got["log"].rows == [
        {"step": "papers", "reason": "test part of the split", "n_in": 3, "n_out": 2, "n_dropped": 1},
        {"step": "windows", "reason": "windows of test-part papers", "n_in": 9, "n_out": 6, "n_dropped": 3}]
    tables.audit_windows(got["papers"]["p-basic"], got["windows"]["p-basic"], SETTINGS, 8)


def test_a_shard_with_an_unlisted_paper_or_window_or_changed_bytes_is_refused(tmp_path, monkeypatch):
    cell, evidence = _cell_on_disk(tmp_path / "a", monkeypatch, extra_paper=paper_row("p-unlisted", ["Ned Ash"]))
    with pytest.raises(contract.ContractError, match="not in the split"):
        cells.read_cell_shard(cell, 1, evidence, fixtures.split())
    stray = {**basic()[1][0], "paper_id": "p-stray"}
    cell, evidence = _cell_on_disk(tmp_path / "b", monkeypatch, extra_window=stray)
    with pytest.raises(contract.ContractError, match="not in its papers"):
        cells.read_cell_shard(cell, 1, evidence, fixtures.split())
    cell, evidence = _cell_on_disk(tmp_path / "c", monkeypatch)
    key = next(k for k in evidence if k[1].endswith("s1of2/windows.jsonl.gz"))
    evidence[key] = (evidence[key][0], "0" * 64)
    with pytest.raises(sources.SourceError, match="sha256"):
        cells.read_cell_shard(cell, 1, evidence, fixtures.split())
    with pytest.raises(sources.SourceError):
        cells.read_cell_shard(cell, 3, evidence, fixtures.split())
