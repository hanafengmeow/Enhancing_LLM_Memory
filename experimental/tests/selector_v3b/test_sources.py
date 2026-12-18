"""The pinned source inventory: which recognition cells are complete, and that a file is read only when its bytes and
sha256 are the pinned ones."""

import hashlib

import pytest

from experimental.selector_v3b import sources


def test_the_two_pinned_csvs_are_the_design_notes_bytes():
    cfg = sources.load_config()
    for key in ("sources_csv", "evidence_csv"):
        file = sources.CONFIG_DIR / cfg[key]["file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == cfg[key]["sha256"]


def test_exactly_three_paper_b_cells_are_complete_and_all_nine_popqa_ones():
    cells = sources.load_cells()
    assert sources.complete_cells(cells, "starts_choice", "B") == [
        ("llama-3.3-70b", 8), ("qwen2.5-72b", 8), ("qwen2.5-72b", 16)]
    assert len(sources.complete_cells(cells, "popqa", "B")) == 9
    assert len(sources.complete_cells(cells, "starts_choice", "A")) == 9


@pytest.mark.parametrize("model, k", [("qwen3-32b", 8), ("qwen3-32b", 32), ("qwen2.5-72b", 32), ("llama-3.3-70b", 16)])
def test_a_partial_or_missing_paper_b_cell_is_unavailable_never_zero(model, k):
    with pytest.raises(sources.UnavailableCell):
        sources.require_complete(sources.load_cells(), "starts_choice", model, k, "B")


def test_a_complete_cell_gives_its_run_prefix_pool_and_prompt_hash():
    cell = sources.require_complete(sources.load_cells(), "starts_choice", "qwen2.5-72b", 16, "B")
    assert cell["run_prefix"] == "2026-12-17_qwen2.5-72b_comparative-k16-v2"
    assert cell["pool"] == "people/2026-12-09_qwen2.5-72b_starts-first16-v3"
    assert cell["expected_shards"] == 20 and cell["items_on_cards"] == 9108
    assert cell["prompt_sha256"].startswith("a002204d")


def test_the_shard_files_of_a_cell_come_from_the_evidence_index_and_never_from_a_smoke_run():
    cell = sources.require_complete(sources.load_cells(), "starts_choice", "llama-3.3-70b", 8, "B")
    files = sources.cell_files(cell, sources.load_evidence())
    assert len(files) == 12 and all(set(f) == {"papers.jsonl.gz", "windows.jsonl.gz"} for f in files.values())
    assert all("smoke" not in rel for f in files.values() for _, rel, _, _ in f.values())
    assert sorted(files) == list(range(1, 13))


def test_a_pinned_file_is_refused_when_its_bytes_changed(tmp_path):
    file = tmp_path / "x.csv"
    file.write_text("abc")
    sha = hashlib.sha256(b"abc").hexdigest()
    assert sources.verified(file, 3, sha) == file
    with pytest.raises(sources.SourceError, match="sha256"):
        sources.verified(file, 3, "0" * 64)
    with pytest.raises(sources.SourceError, match="bytes"):
        sources.verified(file, 4, sha)
    with pytest.raises(sources.SourceError, match="missing"):
        sources.verified(tmp_path / "none.csv", 3, sha)


# -- findings of the independent review (2026-12-18) --------------------------

def test_a_cell_with_blank_or_zero_counts_is_never_complete():
    cell = {"signal": "B", "expected_shards": 12, "complete_cards": 12, "verified_pairs": 12,
            "ab_identical_items": 9108, "items_on_cards": 9108}
    assert sources.is_complete(cell) and sources.is_complete({**cell, "signal": "A", "ab_identical_items": None})
    for change in ({"expected_shards": None, "complete_cards": None, "verified_pairs": None},
                   {"ab_identical_items": None, "items_on_cards": None},
                   {"expected_shards": 0, "complete_cards": 0, "verified_pairs": 0},
                   {"verified_pairs": None}, {"items_on_cards": 0, "ab_identical_items": 0}):
        assert not sources.is_complete({**cell, **change}), change


def test_the_nested_settings_are_key_checked_too():
    cfg = sources.load_config()
    sources.check_nested(cfg)
    for section, key in (("roots", "inventory"), ("smoke", "b_cell")):
        broken = {**cfg, section: {**cfg[section], key: {**cfg[section][key], "typo": 1}}}
        with pytest.raises(Exception, match="typo"):
            sources.check_nested(broken)
    with pytest.raises(Exception, match="counts"):
        sources.check_nested({**cfg, "split": {**cfg["split"], "counts": {"build": 1, "tune": 1}}})
