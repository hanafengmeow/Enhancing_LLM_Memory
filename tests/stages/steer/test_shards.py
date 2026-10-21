"""The score shards (elm.stages.steer.shards): rows sorted into one file per layer and position, the index
with row counts and sha256, and the resume: the pairs already written, a torn last line cut off and redone."""

import json

from elm.common.files import iter_jsonl_resume, sha256_file
from elm.stages.steer.results import BASELINE, SCORES_INDEX_FILE, list_shards, scores_dir
from elm.stages.steer.settings import Setting
from elm.stages.steer.shards import ScoreStore

A = Setting("real", "c1", "mean", 0, 2, 0.1, "p1_and_generated", 1)
B = Setting("random", "none", "none", 1, 2, 0.1, "p1_and_generated", 1)        # the same shard as A
C = Setting("real", "c1", "mean", 0, 2, 0.1, "all", 1)                         # the same layer, another position
D = Setting("real", "c1", "pca", 0, 0, 0.3, "p1_and_generated", -1)


def _row(pid, sid, value=1.0):
    return {"paper_id": pid, "setting_id": sid, "margin_all": value, "candidate_logp": [[-1.0, -2.0]]}


def test_rows_go_to_the_shard_of_their_layer_and_position(tmp_dir):
    store = ScoreStore(tmp_dir, [A, B, C, D])
    assert store.shard_of == {BASELINE: "baseline", A.setting_id: "L2_p1gen", B.setting_id: "L2_p1gen", C.setting_id: "L2_all", D.setting_id: "L0_p1gen"}
    assert store.meta["baseline"] == (-1, "none") and store.meta["L2_all"] == (2, "all")
    store.append([_row("p", BASELINE), _row("p", A.setting_id), _row("p", B.setting_id), _row("p", C.setting_id, float("nan"))])
    assert [p.name for p in list_shards(tmp_dir)] == ["baseline.jsonl", "L2_all.jsonl", "L2_p1gen.jsonl"]
    assert [r["setting_id"] for r in iter_jsonl_resume(scores_dir(tmp_dir) / "L2_p1gen.jsonl")] == [A.setting_id, B.setting_id]
    assert next(iter_jsonl_resume(scores_dir(tmp_dir) / "L2_all.jsonl"))["margin_all"] is None          # NaN written as null
    assert store.done() == {("p", BASELINE), ("p", A.setting_id), ("p", B.setting_id), ("p", C.setting_id)}
    assert ScoreStore(tmp_dir, []).done() == {("p", BASELINE), ("p", A.setting_id), ("p", B.setting_id), ("p", C.setting_id)}


def test_index_lists_every_shard_with_rows_bytes_and_sha256(tmp_dir):
    store = ScoreStore(tmp_dir, [A, C])
    store.append([_row("p", BASELINE), _row("q", BASELINE), _row("p", A.setting_id), _row("p", C.setting_id)])
    index = store.write_index()
    assert index == json.loads((scores_dir(tmp_dir) / SCORES_INDEX_FILE).read_text(encoding="utf-8"))
    assert index["n_rows"] == 4 and index["n_shards"] == 3 and index["columns"][0] == "paper_id"
    by = {s["shard"]: s for s in index["shards"]}
    assert list(by) == ["baseline", "L2_all", "L2_p1gen"] and by["baseline"]["n_rows"] == 2 and by["L2_all"]["n_rows"] == 1
    assert by["L2_p1gen"] == {"shard": "L2_p1gen", "file": "scores/L2_p1gen.jsonl", "layer": 2, "position": "p1_and_generated", "n_rows": 1,
                              "bytes": (scores_dir(tmp_dir) / "L2_p1gen.jsonl").stat().st_size,
                              "sha256": sha256_file(scores_dir(tmp_dir) / "L2_p1gen.jsonl")}
    assert by["baseline"]["layer"] == -1 and by["baseline"]["position"] == "none"
    store.append([_row("q", A.setting_id)])
    assert store.write_index()["n_rows"] == 5 and json.loads((scores_dir(tmp_dir) / SCORES_INDEX_FILE).read_text())["shards"][2]["n_rows"] == 2   # rebuilt in full


def test_resume_after_a_torn_last_line(tmp_dir, capsys):
    store = ScoreStore(tmp_dir, [A, C])
    store.append([_row("p", BASELINE), _row("p", A.setting_id), _row("q", A.setting_id), _row("p", C.setting_id)])
    shard = store.file("L2_p1gen")
    clean = shard.read_bytes()
    with open(shard, "ab") as f:
        f.write(json.dumps(_row("r", A.setting_id))[:20].encode())                               # killed in the middle of a write
    done = ScoreStore(tmp_dir, [A, C]).done()
    assert ("r", A.setting_id) not in done and ("q", A.setting_id) in done and len(done) == 4
    assert shard.read_bytes() == clean and "torn last line" in capsys.readouterr().out
    store.append([_row("r", A.setting_id)])                                                      # the redone row lands on a clean line
    assert [r["paper_id"] for r in iter_jsonl_resume(shard)] == ["p", "q", "r"] and ("r", A.setting_id) in store.done()
    assert store.write_index()["n_rows"] == 5
