"""The paper combinations of docs/experiment_design.md step 4 end to end on the tiny model (elm.stages.vectors.pipeline,
reuse.py): the run of the largest combination (known + notsure + recalled) computes the differences once, without
checks; a run of a smaller combination reads its rows with no model; and the refusals of a diffs run that does not fit."""

import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.vectors import pipeline  # noqa: E402
from elm.stages.vectors.diffs import DIFF, diffs_file, load_collected  # noqa: E402
from elm.stages.vectors.results import (CHECKS_FILE, STATES_FILE, TYPICAL_NORM_FILE, load_build_false_lists,  # noqa: E402
                                        load_manifest, load_typical_norm, load_vectors)

from .conftest import POOL_MARGINS, POOL_OUTCOMES, _runs  # noqa: E402
from .test_pipeline import POOL_GRID, patched_pool  # noqa: E402, F401

# Four known, one notsure and one recalled build paper; a known and an unknown tune paper.
PARTS = [("build", "known")] * 4 + [("build", "notsure"), ("build", "recalled"), ("tune", "known"), ("tune", "unknown")]
ALL3 = {"groups": ["known", "notsure", "recalled"]}
NO_CHECKS = {**POOL_GRID, "checks": False}


@pytest.fixture()
def combos(patched_pool, tmp_dir, pool_papers, monkeypatch):
    r = _runs(tmp_dir, monkeypatch, pool_papers, name="combo", parts=PARTS, margins=POOL_MARGINS, outcomes=POOL_OUTCOMES)
    big = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "knr"), split_tag="combo", grid=NO_CHECKS,
                               papers=ALL3)
    return r, big


def test_the_largest_combination_builds_from_three_groups_without_checks(combos, pool_papers):
    r, big = combos
    card = runs.read_run_card(big)
    ids = [p["paper_id"] for p in pool_papers[:6]]
    assert card["status"] == "complete" and card["n_papers"] == 6
    assert card["settings"]["groups"] == ["known", "notsure", "recalled"] and card["settings"]["checks"] is False
    assert load_collected(diffs_file(big, "c1"))["paper_ids"] == ids
    assert load_collected(diffs_file(big, "c1"))["groups"] == ["known"] * 4 + ["notsure", "recalled"]
    assert not (big / STATES_FILE).exists() and not (big / CHECKS_FILE).exists()            # no tune states, no checks
    assert (load_manifest(big)["groups"] == "known+notsure+recalled").all()
    assert "No tune states were kept and no checks were run" in " ".join(card["result_sentences"])


def test_a_smaller_combination_reads_the_differences_with_no_model(combos, pool_papers, monkeypatch):
    """The run of ``known`` takes the 4 known rows of the big run, its false lists, its typical norm and its model
    identity, and loads no model; its vectors are the average of exactly those rows."""
    r, big = combos
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    small = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "k"), split_tag="combo", grid=NO_CHECKS,
                                 diffs_run=str(big))
    card, big_card = runs.read_run_card(small), runs.read_run_card(big)
    known = [p["paper_id"] for p in pool_papers[:4]]
    assert card["status"] == "complete" and card["n_papers"] == 4 and card["settings"]["groups"] == ["known"]
    assert card["settings"]["diffs_run"] == runs.run_ref(big) and runs.run_ref(big) in card["upstream_runs"]
    assert {k: card["settings"].get(k) for k in ("model_revision", "chat_template_sha256")} == \
        {k: big_card["settings"].get(k) for k in ("model_revision", "chat_template_sha256")}
    big_lists = load_build_false_lists(big)
    assert load_build_false_lists(small) == {pid: big_lists[pid] for pid in known}            # the big run's lists
    assert load_typical_norm(small).equals(load_typical_norm(big)) and (small / TYPICAL_NORM_FILE).exists()
    assert not diffs_file(small, "c1").exists()                                              # read, not copied
    rows = load_collected(diffs_file(big, "c1"))[DIFF][:4].float().mean(dim=0)
    mean = next(v for v in load_vectors(small) if v["kind"] == "real" and v["aggregation"] == "mean")
    assert torch.allclose(mean["vector"], rows / rows.norm(dim=-1, keepdim=True), atol=1e-5)
    assert f"{runs.run_ref(big)}/diffs_c1.pt" in (small / "README.md").read_text(encoding="utf-8")


def test_a_diffs_run_that_does_not_fit_is_refused(combos, monkeypatch):
    """Another negatives rule, a combination the diffs run does not hold, tune states it never kept: refused before
    anything is written, and with no model."""
    r, big = combos
    known_only = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "k_gpu"), split_tag="combo", grid=NO_CHECKS)
    reused = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "k1"), split_tag="combo", grid=NO_CHECKS,
                                  diffs_run=str(big))
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    with pytest.raises(runs.UpstreamError, match="differs in \\['negatives'\\]"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "bad1"), split_tag="combo",
                             grid={**NO_CHECKS, "negatives": "measure_items"}, diffs_run=str(big))
    with pytest.raises(runs.UpstreamError, match="lacks 2 of this run's 6 build papers"):     # it holds the known rows only
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "bad2"), split_tag="combo", grid=NO_CHECKS,
                             papers=ALL3, diffs_run=str(known_only))
    with pytest.raises(runs.UpstreamError, match="took its differences from"):              # no chains of diffs runs
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "bad4"), split_tag="combo", grid=NO_CHECKS,
                             diffs_run=str(reused))
    diffs_file(known_only, "c1").rename(known_only / "moved.pt")                      # a clone without the git-ignored file
    with pytest.raises(runs.UpstreamError, match="has no diffs_c1.pt here"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "bad5"), split_tag="combo", grid=NO_CHECKS,
                             diffs_run=str(known_only))
    assert not (r.dir / "bad5").exists()                                              # refused before the folder is made
    with pytest.raises(runs.UpstreamError, match="kept the states of 0 tune papers"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "bad3"), split_tag="combo", grid=POOL_GRID,
                             diffs_run=str(big))
    assert not (r.dir / "bad1").exists() or not any((r.dir / "bad1").iterdir())
