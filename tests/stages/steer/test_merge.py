"""A steer run on a 2 x 2 grid (two layers x two strengths, one random control per cell) in two shards merged
back (elm.stages.steer.merge) equals the unsharded run on the tiny random model, in score mode (the score shards
byte for byte, scores/index.json, the summaries and kept_settings.json) and in a generate mode (first_name: every
content column row for row, ``batch_id`` apart; the summaries byte for byte); the merge loads no model; the shards
of a sharded test run do not count as a finished test run."""

import json

import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.common.files import compressed_path, iter_lines  # noqa: E402
from elm.common.shards import shard_dir, take_shard  # noqa: E402
from elm.stages.split.results import papers_of  # noqa: E402
from elm.stages.steer import held_out, pipeline  # noqa: E402
from elm.stages.steer.results import (FIRST_NAMES_FILE, GRID_FILE, KEPT_FILE, SCORES_INDEX, list_shards,  # noqa: E402
                                      load_rows, sign_file, summary_by_group_file, summary_file)

GRID = {"methods": ["c1"], "aggregations": ["mean"], "layers": [1, 2], "alphas": "multiples", "alpha_multiples": [1, 2],
        "n_random_controls": 1, "batch_size": 8}
PAPERS = {"parts": ["tune", "build"], "groups": ["known", "recalled", "unknown"]}
NAME = "2026-10-16_qwen3-0.6b_x"


@pytest.fixture()
def patched(tiny_model, tokenizer, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))


def steer(toy, mode, run_dir, **kw):
    keep = {"metric": "margin_all" if mode == "score" else "first_is_any_true", "top_settings": 1}
    return pipeline.run_steer(mode, [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy",
                              papers=PAPERS, grid={**GRID, "keep": keep}, **kw)


def without_batch(df):
    return df.drop(columns="batch_id").to_dict("records")


@pytest.mark.parametrize("mode", ["score", "first_name"])
def test_two_shards_merged_equal_the_unsharded_run(patched, toy, five_papers, mode, monkeypatch):
    ref = steer(toy, mode, toy.dir / "ref" / NAME)
    out = toy.dir / NAME
    chosen = papers_of(toy.split_df, PAPERS["parts"], PAPERS["groups"])
    assert len(chosen) == 5
    for k in (1, 2):
        d = steer(toy, mode, shard_dir(out, k, 2), shard=(k, 2))
        card = runs.read_run_card(d)
        assert card["status"] == "complete" and card["shard"] == {"k": k, "n": 2} == card["settings"]["shard"]
        assert set(load_rows(d, mode)["paper_id"]) == {p["paper_id"] for p in take_shard(chosen, (k, 2))}
        assert card["n_papers"] == len(take_shard(chosen, (k, 2)))
        assert not (d / summary_file(mode)).exists() and not (d / KEPT_FILE).exists()   # a shard: the merge summarizes
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the merge must not load the model"))
    assert steer(toy, mode, shard_dir(out, 1, 2), shard=(1, 2)) == shard_dir(out, 1, 2)   # submitted again: nothing to do, no model
    assert steer(toy, mode, out, merge_shards=2) == out
    card, ref_card = runs.read_run_card(out), runs.read_run_card(ref)
    assert card["status"] == "complete" and card["shard"] is None and card["settings"]["shard"] is None
    assert card["shards"] == [runs.run_ref(shard_dir(out, k, 2)) for k in (1, 2)]
    for key in ("n_papers", "n_known_papers", "n_papers_by_group", "n_settings", "n_settings_tried", "n_kept", "mode", "upstream_runs"):
        assert card[key] == ref_card[key], key
    assert card["n_papers"] == 5 and card["n_settings"] == 8                        # 2 layers x 2 alphas x (real + random)
    assert (out / GRID_FILE).read_bytes() == (ref / GRID_FILE).read_bytes()
    if mode == "score":
        assert [p.name for p in list_shards(out)] == [p.name for p in list_shards(ref)] == ["baseline.jsonl", "L1_p1gen.jsonl", "L2_p1gen.jsonl"]
        for a, b in zip(list_shards(out), list_shards(ref)):
            assert a.read_bytes() == b.read_bytes(), a.name                        # a score row's batch names the paper and the push group
        assert json.loads((out / SCORES_INDEX).read_text()) == json.loads((ref / SCORES_INDEX).read_text())
    else:
        merged, expected = load_rows(out, mode), load_rows(ref, mode)
        assert without_batch(merged) == without_batch(expected) and len(merged) == 5 * 9   # batch_id: the batch inside the shard
        assert sum(1 for _ in iter_lines(out / FIRST_NAMES_FILE)) == 45 and len(merged) == 45
        assert not (out / FIRST_NAMES_FILE).exists() and compressed_path(out / FIRST_NAMES_FILE).exists()   # compressed once complete
    for name in (summary_file(mode), summary_by_group_file(mode), sign_file(mode), KEPT_FILE, "README.md"):
        assert (out / name).read_bytes() == (ref / name).read_bytes(), name


def test_the_rows_each_shard_file_must_hold_come_from_the_grid_and_the_shard_s_papers():
    """Review of 2026-10-21, finding 3: a steer shard's card records no expected count (the H200 shards running now
    were written by older code), so the merge computes it: in a generate mode every setting and the baseline (the
    whole grid) times the shard's papers (common/shards.take_shard); in score mode the settings of a score shard's
    layer and position (the baseline file: one row) times the shard's papers that have candidate lists. Without
    the number of shards nothing is counted."""
    from elm.stages.steer import merge as steer_merge
    from elm.stages.steer.settings import Setting, baseline_dict
    papers = [{"paper_id": f"p{i}", "group": "known", "authors": ["A", "B"]} for i in range(5)]
    real = [Setting("real", "c1", "mean", 0, L, 0.1, "p1_and_generated", 1).to_dict() for L in (1, 2)]
    grid = [baseline_dict(), *real, Setting("random", "none", "none", 1, 1, 0.1, "p1_and_generated", 1).to_dict()]
    spec = steer_merge.steer_spec("answers", None, papers, grid, None, n_shards=2)       # shard 1: p0, p2, p4; shard 2: p1, p3
    assert spec.expected_rows("answers.jsonl", 1) == 4 * 3 and spec.expected_rows("answers.jsonl", 2) == 4 * 2
    assert spec.expected_rows("other.jsonl", 1) is None
    spec = steer_merge.steer_spec("score", None, papers, grid, {"p0": {}, "p1": {}, "p2": {}}, n_shards=2)   # p3, p4 have no lists
    assert spec.expected_rows("scores/baseline.jsonl", 1) == 2 and spec.expected_rows("scores/baseline.jsonl", 2) == 1
    assert spec.expected_rows("scores/L1_p1gen.jsonl", 1) == 2 * 2 and spec.expected_rows("scores/L1_p1gen.jsonl", 2) == 2 * 1
    assert spec.expected_rows("scores/L2_p1gen.jsonl", 1) == 1 * 2 and spec.expected_rows("scores/L3_p1gen.jsonl", 1) is None
    assert steer_merge.steer_spec("answers", None, papers, grid, None).expected_rows("answers.jsonl", 1) is None


def test_the_shards_of_a_sharded_test_run_are_not_a_second_test(toy, tmp_dir, monkeypatch):
    """Plan v3 section 7 (the test runs once) with shards: the complete shards of the test run being written or
    merged are its parts, not an earlier test; another run's shards and the merged run count."""
    from .test_pipeline import _steer_run
    monkeypatch.setattr(runs, "path", lambda key: tmp_dir)
    root = tmp_dir / "runs" / "steer"
    own = "2026-10-16_qwen3-0.6b_v3_test"
    _steer_run(root / f"{own}.shard1of2", toy, parts=["test"])
    _steer_run(root / f"{own}.shard2of2", toy, parts=["test"])
    assert held_out.finished_test_runs(toy.split_sha256, own) == []
    assert held_out.finished_test_runs(toy.split_sha256, "2026-10-17_qwen3-0.6b_v3_test") == [f"steer/{own}.shard1of2", f"steer/{own}.shard2of2"]
    _steer_run(root / own, toy, parts=["test"])
    assert held_out.finished_test_runs(toy.split_sha256, own) == [f"steer/{own}"]   # the merged test run itself counts


def test_a_run_recorded_with_the_old_group_names_is_the_same_run(patched, toy):
    """A run.json with the old ``papers.groups`` (before 2026-10-18: target / guard / control) is the same run as one
    asked with today's names or with the old ones (an old experiment file): complete -> nothing to do; stopped ->
    continued, not refused for "other settings"; other groups are still refused."""
    out, old = toy.dir / "renamed", {"parts": PAPERS["parts"], "groups": ["target", "guard", "control"]}
    steer(toy, "score", out)
    runs.write_run_card(out, settings={**runs.read_run_card(out)["settings"], "papers": old})   # as recorded before the rename
    for papers in (PAPERS, old):
        assert pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(out), split_tag="toy", papers=papers,
                                  grid={**GRID, "keep": {"metric": "margin_all", "top_settings": 1}}) == out   # nothing to do
    runs.write_run_card(out, status="started")                              # stopped mid-way: continued with today's names
    assert steer(toy, "score", out) == out and runs.read_run_card(out)["status"] == "complete"
    with pytest.raises(runs.RunConfigError, match="papers"):
        pipeline.run_steer("score", [str(toy.vectors)], model="qwen3-0.6b", run_dir=str(out), split_tag="toy",
                           papers={"parts": PAPERS["parts"], "groups": ["known"]}, grid={**GRID, "keep": {"metric": "margin_all", "top_settings": 1}})



def test_a_chain_task_with_every_row_written_loads_no_model(patched, toy, monkeypatch):
    """A task killed after its last row but before its run card said complete: the next task of the chain finds every
    (paper, setting) written, loads no model and only finishes the run (summaries, or for a shard its card)."""
    import elm.llm.loading
    d = steer(toy, "first_name", toy.dir / "chain" / NAME)
    card = runs.read_run_card(d)
    runs.write_run_card(d, status=runs.STARTED)                                     # as if killed before the end
    assert runs.read_run_card(d)["status"] == "started" and card["status"] == "complete"
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("nothing is left: no model"))
    assert steer(toy, "first_name", d) == d and runs.read_run_card(d)["status"] == "complete"
    assert (d / summary_file("first_name")).exists()
