"""Reading a PopQA cell from the stored runs (a small tree written here in their layout): every file is opened only
with its pinned bytes, the recognize run's card names its upstream runs, and the counts say what was joined and what
is missing."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from experimental.selector_v3b import contract, sources
from experimental.selector_v3b.interface import popqa_source

CFG = sources.load_config()
RUNS = "popqa/data/runs"
CELL = {"task": "popqa", "model": "tiny-model", "K": 8, "signal": "A", "run_prefix": "2026-01-02_tiny-model_binary-k8-v1",
        "pool": "merge/2026-01-01_tiny-model_starts-first8", "expected_shards": 2, "complete_cards": 2,
        "verified_pairs": 2, "items_on_cards": 3, "prompt_sha256": "p" * 64}


def start(index: int, text: str, logps: list[float]) -> dict:
    return {"candidate": index, "start": {"rank": index + 1, "logp": -0.5 * (index + 1)}, "text": text,
            "n_tokens": len(logps) - 1, "token_logps": logps, "forward_sum": sum(logps),
            "forward_mean": sum(logps) / len(logps), "finish_reason": "stop"}


def write(root: Path, relative: str, rows) -> None:
    file = root / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    if relative.endswith(".gz"):
        with gzip.open(file, "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    else:
        file.write_text(json.dumps(rows))


def tree(root: Path, drop_binary_of: str | None = None) -> dict:
    """Three question texts in two recognize shards; t3 has an empty pool; an extra text of another dataset in the
    merge, greedy and answer runs. Returns the pins of every file, as the backup manifest would list them."""
    texts = {"t1": ["q1", "q7"], "t2": ["q2"], "t3": ["q3"]}
    opts = {"t1": [(0, "politician", [0, 2]), (1, "footballer", [1])], "t2": [(0, "Paris", [0, 1, 3])], "t3": []}
    merge = [{"text_id": t, "options": [{"option": o, "text": x, "normal": x.lower(), "candidates": c,
                                         "spellings": [[x, len(c)]]} for o, x, c in opts[t]]} for t in texts]
    merge.append({"text_id": "other-dataset", "options": []})
    write(root, f"{RUNS}/merge/2026-01-01_tiny-model_starts-first8/options.jsonl.gz", merge)
    answers = [{"text_id": "t1", "candidates": [start(0, "politician", [-0.2, -0.1]), start(1, "footballer", [-1.0, -0.2]),
                                                start(2, "politician", [-0.6, -0.1]), start(9, "late", [-1.0, -1.0])]},
               {"text_id": "t2", "candidates": [start(0, "Paris", [-0.1, -0.1]), start(1, "Paris", [-0.3, -0.1]),
                                                start(3, "Paris", [-0.9, -0.1])]},
               {"text_id": "t3", "candidates": []}, {"text_id": "other-dataset", "candidates": []}]
    write(root, f"{RUNS}/answer/2026-01-01_tiny-model_starts-all.shard1of2/candidates.jsonl.gz", answers[:2])
    write(root, f"{RUNS}/answer/2026-01-01_tiny-model_starts-all.shard2of2/candidates.jsonl.gz", answers[2:])
    greedy = [{"text_id": "t1", "text": "footballer", "finish_reason": "stop"},
              {"text_id": "t2", "text": "Lyon", "finish_reason": "stop"},
              {"text_id": "t3", "text": "", "finish_reason": "stop"},
              {"text_id": "other-dataset", "text": "x", "finish_reason": "stop"}]
    write(root, f"{RUNS}/greedy/2026-01-01_tiny-model_greedy-all.shard1of2/greedy.jsonl.gz", greedy[:2])
    write(root, f"{RUNS}/greedy/2026-01-01_tiny-model_greedy-all.shard2of2/greedy.jsonl.gz", greedy[2:])
    for shard, ids in ((1, ["t1", "t3"]), (2, ["t2"])):
        folder = f"{RUNS}/recognize/{CELL['run_prefix']}.shard{shard}of2"
        write(root, f"{folder}/pools.jsonl.gz", [{"text_id": t, "qids": texts[t], "question": "?", "options": [
            {"option": o, "text": x, "normal": x.lower()} for o, x, _ in opts[t]]} for t in ids])
        write(root, f"{folder}/binary.jsonl.gz", [
            {"question_id": t, "candidate_id": o, "text": x, "l_yes": -0.5, "l_no": -1.0 - o, "score": 0.5 + o,
             "label_mass": 0.9} for t in ids for o, x, _ in opts[t] if t != drop_binary_of])
        write(root, f"{folder}/run.json", {"status": "complete", "settings": {
            "model": "tiny-model", "k": 8, "method": "binary", "pool": CELL["pool"], "model_revision": "rev0",
            "prompt_sha256": "p" * 64}, "upstream_runs": [
                "answer/2026-01-01_tiny-model_starts-all.shard1of2", "answer/2026-01-01_tiny-model_starts-all.shard2of2",
                "judge/2026-01-01_tiny-model_starts-all", CELL["pool"]]})
    return {str(p.relative_to(root)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in root.rglob("*") if p.is_file()}


def test_a_cell_becomes_one_transfer_item_a_question_text_with_counts_of_what_joined(tmp_path):
    pins = tree(tmp_path)
    out = popqa_source.read_cell(tmp_path, CELL, pins, CFG["popqa"]["split_version"])
    assert [i["item_id"] for i in out["items"]] == ["t1", "t3", "t2"]        # shard by shard, in pool order
    assert all((i["task"], i["part"], i["k"], i["model_revision"]) == ("popqa", "transfer", 8, "rev0") for i in out["items"])
    assert out["outside"] == {"t1": {"qids": ["q1", "q7"]}, "t3": {"qids": ["q3"]}, "t2": {"qids": ["q2"]}}
    c = out["counts"]
    assert (c["texts"], c["qids"], c["candidates"], c["empty_pools"]) == (3, 4, 3, 1)
    assert (c["a_rows"], c["candidates_without_a"], c["candidates_with_unknown_path"]) == (3, 0, 0)
    assert (c["greedy_in_pool"], c["greedy_not_in_pool"], c["greedy_empty"]) == (1, 1, 1)
    t1 = out["items"][0]
    assert t1["candidates"][0]["support_starts"] == [0, 2] and t1["incumbents"][0]["candidate_id"] == 1
    assert t1["source_hashes"]["merge"] == pins[f"{RUNS}/merge/2026-01-01_tiny-model_starts-first8/options.jsonl.gz"][1]
    contract.check_item(t1)


def test_a_question_without_its_a_rows_is_unavailable_and_counted(tmp_path):
    pins = tree(tmp_path, drop_binary_of="t2")
    out = popqa_source.read_cell(tmp_path, CELL, pins, CFG["popqa"]["split_version"])
    assert out["counts"]["candidates_without_a"] == 1 and out["counts"]["a_rows"] == 2
    assert out["items"][2]["candidates"][0]["a_state"] == contract.UNAVAILABLE


def test_a_file_that_is_not_its_pinned_bytes_or_is_not_pinned_is_refused(tmp_path):
    pins = tree(tmp_path)
    key = f"{RUNS}/merge/2026-01-01_tiny-model_starts-first8/options.jsonl.gz"
    with pytest.raises(sources.SourceError, match="sha256"):
        popqa_source.read_cell(tmp_path, CELL, {**pins, key: (pins[key][0], "0" * 64)}, "popqa_transfer_v1")
    with pytest.raises(sources.SourceError, match="not in the backup manifest"):
        popqa_source.read_cell(tmp_path, CELL, {k: v for k, v in pins.items() if k != key}, "popqa_transfer_v1")


def test_a_card_of_another_model_k_or_pool_and_a_missing_greedy_shard_are_refused(tmp_path):
    pins = tree(tmp_path)
    with pytest.raises(sources.SourceError, match="K"):
        popqa_source.read_cell(tmp_path, {**CELL, "K": 16}, pins, "popqa_transfer_v1")
    with pytest.raises(sources.SourceError, match="pool"):
        popqa_source.read_cell(tmp_path, {**CELL, "pool": "merge/other"}, pins, "popqa_transfer_v1")
    (tmp_path / f"{RUNS}/greedy/2026-01-01_tiny-model_greedy-all.shard2of2/greedy.jsonl.gz").unlink()
    with pytest.raises(sources.SourceError, match="greedy"):
        popqa_source.read_cell(tmp_path, CELL, pins, "popqa_transfer_v1")


def test_the_manifest_text_is_parsed_into_pins():
    text = "path,kind,bytes,sha256,hf_path,uploaded\npopqa/a.gz,file,12,abc,popqa/a.gz,2026-12-09\npopqa/d,dir,,,,\n"
    assert popqa_source.parse_manifest(text) == {"popqa/a.gz": (12, "abc")}


def test_the_frozen_columns_of_a_cell_are_counted_without_fitting(tmp_path):
    out = popqa_source.read_cell(tmp_path, CELL, tree(tmp_path), "popqa_transfer_v1")
    tables = popqa_source.frozen_tables(out["items"], CFG)
    s = tables["summary"]
    assert (s["items"], s["items_with_pairs"], s["pairs"], s["items_refused_by_reference"]) == (3, 1, 1, 0)
    stages = {r["stage"] for r in tables["ledger"]}
    assert stages == {"v2", "b1", "b3"} and len([r for r in tables["ledger"] if r["stage"] == "v2"]) == 58
    by = {r["feature"]: r for r in tables["ledger"]}
    assert by["old_first_pos_frac"]["reason"] == "kept by the frozen reference: constant"
    assert "t1" not in repr(tables) and "politician" not in repr(tables)


# -- second independent review (2026-12-18) --------------------------------------------------------------------

def test_an_item_names_the_answer_and_greedy_files_it_was_read_from(tmp_path):
    pins = tree(tmp_path)
    out = popqa_source.read_cell(tmp_path, CELL, pins, "popqa_transfer_v1")
    t1, t3 = out["items"][0], out["items"][1]
    assert t1["source_hashes"]["answers"] == pins[f"{RUNS}/answer/2026-01-01_tiny-model_starts-all.shard1of2/candidates.jsonl.gz"][1]
    assert t3["source_hashes"]["greedy"] == pins[f"{RUNS}/greedy/2026-01-01_tiny-model_greedy-all.shard2of2/greedy.jsonl.gz"][1]


def test_two_greedy_runs_of_one_model_are_refused_not_mixed(tmp_path):
    pins = tree(tmp_path)
    extra = f"{RUNS}/greedy/2026-01-05_tiny-model_greedy-all.shard1of2/greedy.jsonl.gz"
    write(tmp_path, extra, [{"text_id": "t1", "text": "x", "finish_reason": "stop"}])
    file = tmp_path / extra
    pins = {**pins, extra: (file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest())}     # pinned, too
    with pytest.raises(sources.SourceError, match="no single complete greedy-all run"):
        popqa_source.read_cell(tmp_path, CELL, pins, "popqa_transfer_v1")


def test_cards_that_disagree_on_revision_or_upstream_and_a_text_in_two_files_are_refused(tmp_path):
    pins = tree(tmp_path)
    card_file = tmp_path / f"{RUNS}/recognize/{CELL['run_prefix']}.shard2of2/run.json"
    card = json.loads(card_file.read_text())
    card["settings"]["model_revision"] = "rev9"
    card_file.write_text(json.dumps(card))
    repinned = {**pins, str(card_file.relative_to(tmp_path)): (card_file.stat().st_size,
                                                               hashlib.sha256(card_file.read_bytes()).hexdigest())}
    with pytest.raises(sources.SourceError, match="model_revision"):
        popqa_source.read_cell(tmp_path, CELL, repinned, "popqa_transfer_v1")
    pins = tree(tmp_path)
    dup = f"{RUNS}/answer/2026-01-01_tiny-model_starts-all.shard2of2/candidates.jsonl.gz"
    write(tmp_path, dup, [{"text_id": "t3", "candidates": []}, {"text_id": "t1", "candidates": []}])
    file = tmp_path / dup
    with pytest.raises(contract.ContractError, match="two files"):
        popqa_source.read_cell(tmp_path, CELL, {**pins, dup: (file.stat().st_size,
                                                              hashlib.sha256(file.read_bytes()).hexdigest())},
                               "popqa_transfer_v1")
