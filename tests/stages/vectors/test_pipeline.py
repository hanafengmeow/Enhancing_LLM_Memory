"""The vectors stage end to end on the tiny random model: a toy split from a toy label run, real team items,
every file of a run, the manifest kinds, resume, the upstream checks, the false lists of the build texts
drawn from the build part only, and the dev-pool fallback when that pool runs dry (elm.stages.vectors.pipeline)."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.vectors import negatives, pipeline  # noqa: E402
from elm.stages.vectors.diffs import diffs_file, load_collected  # noqa: E402
from elm.stages.vectors.methods import method_module  # noqa: E402
from elm.stages.vectors.results import (BUILD_FALSE_LISTS_FILE, BUILD_LIST_KEYS, CHECK_COLUMNS, CHECKS_FILE,  # noqa: E402
                                        MANIFEST_COLUMNS, REAL, SHUFFLED, STATES_FILE, TYPICAL_NORM_FILE,
                                        load_build_false_lists, load_manifest, load_states, load_typical_norm, load_vectors)

from .conftest import POOL_N_BUILD  # noqa: E402

N_LAYERS, HIDDEN = 3, 32
# The toy split has three build papers of different classes: its false lists come from the team items.
GRID = {"n_shuffled": 2, "n_typical_papers": 2, "n_states_controls": 5, "split_half_repeats": 2, "negatives": "measure_items"}
POOL_GRID = {**GRID, "negatives": "build_pool"}


@pytest.fixture()
def patched(tiny_model, tokenizer, team_items, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))
    monkeypatch.setattr(pipeline, "load_mc_team", lambda: team_items[0])


@pytest.fixture()
def patched_pool(tiny_model, tokenizer, pool_items, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))
    monkeypatch.setattr(pipeline, "load_mc_team", lambda: pool_items)


def test_select_papers_by_part_and_group(toy_runs, five_papers):
    build = pipeline.select_papers(toy_runs.split_df, "build", ["target"])
    assert [p["paper_id"] for p in build] == [p["paper_id"] for p in five_papers[:3]] and build[0]["group"] == "target"
    assert [p["paper_id"] for p in pipeline.select_papers(toy_runs.split_df, "build", ["target"], limit=2)] == \
        [five_papers[0]["paper_id"], five_papers[2]["paper_id"]]                                 # evenly spaced
    assert [p["group"] for p in pipeline.select_papers(toy_runs.split_df, "tune", ["target", "control"])] == ["target", "control"]
    assert pipeline.select_papers(toy_runs.split_df, "tune", ["control"], papers=five_papers) == \
        pipeline.select_papers(toy_runs.split_df, "tune", ["control"])
    margins, strong = pipeline.label_info(toy_runs.label, [p["paper_id"] for p in five_papers[:3]] + ["nope"])
    assert margins[:2] == [-1.0, -0.5] and margins[2] != margins[2] and strong == [True, False, True, False]


@pytest.mark.parametrize("method,group", [("c1", "caa"), ("c2", "open_answer")])
def test_run_vectors_writes_every_file(patched, toy_runs, five_papers, team_items, method, group):
    out = pipeline.run_vectors(method, model="qwen3-0.6b", run_dir=str(toy_runs.dir / "run"), split_tag="toy", grid=GRID)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["settings"]["method"] == method and card["n_papers"] == 3
    assert card["settings"]["negatives"] == "measure_items" and 0 <= card["leakage_share_build_texts"] <= 1
    assert card["upstream_runs"] == [str(toy_runs.label.resolve())] and card["split_name"] == "toy"
    vectors = load_vectors(out)
    assert [v["file"] for v in vectors] == ["vectors_mean.pt", "vectors_median.pt", "vectors_pca.pt", "vectors_shuffled1.pt",
                                             "vectors_shuffled2.pt", "vectors_wmean.pt"]
    for v in vectors:
        assert v["vector"].shape == (N_LAYERS, HIDDEN) and torch.allclose(v["vector"].norm(dim=-1), torch.ones(N_LAYERS), atol=1e-4)
        assert v["method"] == method and v["n_papers"] == 3 and (v["natural_norm"] > 0).all()
    m = load_manifest(out)
    assert tuple(m.columns) == MANIFEST_COLUMNS and len(m) == 6 * N_LAYERS
    assert set(m[m["kind"] == REAL]["aggregation"]) == {"mean", "wmean", "median", "pca"} and sorted(m[m["kind"] == SHUFFLED]["seed"]) == [1] * 3 + [2] * 3
    d = load_collected(diffs_file(out, method))
    assert d["diff"].shape == (3, N_LAYERS, HIDDEN) and d["diff"].dtype == torch.bfloat16
    recs = load_build_false_lists(out)                                       # the team items' lists, recorded
    assert list(recs) == [p["paper_id"] for p in five_papers[:3]] and (out / BUILD_FALSE_LISTS_FILE).exists()
    assert all(r["lists"] == team_items[0][pid]["options"][1:] for pid, r in recs.items())
    s = load_states(out)
    assert s["groups"] == ["target", "control"] and s["pos"].shape == (2, N_LAYERS, HIDDEN) and (out / STATES_FILE).exists()
    t = load_typical_norm(out)
    assert list(t["layer"]) == [0, 1, 2] and (t["n_papers"] == 2).all() and (t["typical_norm"] > 0).all()
    c = pd.read_csv(out / CHECKS_FILE)
    assert tuple(c.columns) == CHECK_COLUMNS and {"split_half", "separation", "cosine_aggregations", "cosine_top_bins"} <= set(c["check"])
    assert set(c[c["check"] == "separation"]["subset"]) == {"tune_target", "tune_control"}
    top = c[c["check"] == "cosine_top_bins"]
    assert len(top) == N_LAYERS and top["other"].iloc[0] == "513-1024,1025-2048,2049-4096,4097+"        # the 4 highest bins of base.yaml
    n_top = sum(p["citation_bin"] in top["other"].iloc[0].split(",") for p in five_papers[:3])
    assert (top["n"] == n_top).all() and (top["value"].notna().all() if n_top else top["value"].isna().all())
    assert (out / "README.md").exists() and (out / TYPICAL_NORM_FILE).exists()
    assert "wmean" in load_vectors(out)[-1]["file"] and load_vectors(out)[-1]["tau"] in (0.5, 1.0, 2.0)


@pytest.mark.parametrize("method", ["c1", "c2"])
def test_build_false_lists_come_from_the_build_part_only(patched_pool, pool_runs, pool_papers, pool_items, tiny_model,
                                                         tokenizer, method):
    """The default (negatives: build_pool): every build paper's lists are teams of other build papers, the
    file records them, the differences are computed on them, the tune states on the team items' lists."""
    out = pipeline.run_vectors(method, model="qwen3-0.6b", run_dir=str(pool_runs.dir / f"pool_{method}"), split_tag="pool",
                               grid=POOL_GRID)
    card = runs.read_run_card(out)
    build, held_out = pool_papers[:POOL_N_BUILD], pool_papers[POOL_N_BUILD:]
    build_ids = [p["paper_id"] for p in build]
    by = {p["paper_id"]: p for p in build}
    assert card["settings"]["negatives"] == "build_pool" and card["settings"]["seed"] == 42 and card["n_papers"] == POOL_N_BUILD
    recs = load_build_false_lists(out)
    assert list(recs) == build_ids and (out / BUILD_FALSE_LISTS_FILE).exists()
    for pid, r in recs.items():
        assert tuple(r) == BUILD_LIST_KEYS and len(r["lists"]) == 3
        assert set(r["sources"]) <= set(build_ids) - {pid}                                 # never a tune or test paper, never itself
        assert r["lists"] == [negatives.true_list(by[s]) for s in r["sources"]]
        assert r["lists"] != pool_items[pid]["options"][1:]                                # not the team item's lists (pool = every paper)
    items = negatives.items_from_records(list(recs.values()), build)
    assert card["leakage_share_build_texts"] == pytest.approx(negatives.leakage_share(items, held_out)) and card["n_held_out_papers"] == 2
    assert card["n_build_short_lists"] == 0
    d = load_collected(diffs_file(out, method))
    assert d["paper_ids"] == build_ids and d["diff"].shape == (POOL_N_BUILD, N_LAYERS, HIDDEN) and d["skipped"] == []
    module = method_module(method)
    c = module.contrast(tiny_model, tokenizer, build[0], items[build_ids[0]])              # the difference on the recorded lists
    assert torch.allclose(d["diff"][0].float(), (module.DIFF_SCALE * (c["pos"] - c["neg"])).to(torch.bfloat16).float())
    s = load_states(out)
    assert s["paper_ids"] == [p["paper_id"] for p in held_out] and s["groups"] == ["target", "control"]
    assert all(v["n_papers"] == POOL_N_BUILD for v in load_vectors(out))
    text = (out / "README.md").read_text(encoding="utf-8")
    assert BUILD_FALSE_LISTS_FILE in text and "leakage share" in text and "build part only" in card["one_line_result"]


def test_dev_pool_tops_up_a_build_pool_that_runs_dry(patched_pool, tmp_dir, pool_papers, monkeypatch, capsys):
    """Split ``pool3``: 3 build targets (a build pool of 2 sources each), 3 tune targets, 1 tune control and 1
    test target. The third list of every build paper comes from a tune paper, never from the test paper; the
    run card counts the papers in the vectors, the lists per paper and the fallbacks; the progress line too."""
    from .conftest import POOL_MARGINS, POOL_OUTCOMES, _runs
    parts = [("build", "target")] * 3 + [("tune", "target")] * 3 + [("tune", "control"), ("test", "target")]
    r = _runs(tmp_dir, monkeypatch, pool_papers, name="pool3", parts=parts, margins=POOL_MARGINS, outcomes=POOL_OUTCOMES)
    out = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "pool3"), split_tag="pool3", grid=POOL_GRID)
    card = runs.read_run_card(out)
    build_ids, dev_ids = [p["paper_id"] for p in pool_papers[:3]], {p["paper_id"] for p in pool_papers[3:7]}
    recs = load_build_false_lists(out)
    assert list(recs) == build_ids
    for pid, rec in recs.items():
        assert tuple(rec) == BUILD_LIST_KEYS and len(rec["lists"]) == 3 and rec["pool_fallback"] == "dev"
        assert set(rec["sources"]) <= {p["paper_id"] for p in pool_papers[:7]} - {pid}     # build + tune, never itself
        assert pool_papers[7]["paper_id"] not in rec["sources"]                               # never the test paper
        assert set(rec["sources"][:2]) <= set(build_ids) and rec["sources"][2] in dev_ids     # the third from the dev pool
    assert card["n_pool_fallback"] == 3 and card["n_papers"] == 3 and card["n_build_short_lists"] == 0
    assert card["lists_per_paper"] == {"0": 0, "1": 0, "2": 0, "3": 3} and card["n_held_out_papers"] == 5
    assert (load_manifest(out)["n_papers"] == 3).all() and all(v["n_papers"] == 3 for v in load_vectors(out))
    assert load_collected(diffs_file(out, "c1"))["paper_ids"] == build_ids
    assert "3 with a list from the build + tune pool" in card["one_line_result"]
    printed = capsys.readouterr().out
    assert "lists per build paper: 0: 0, 1: 0, 2: 0, 3: 3 (3 from the dev pool)" in printed


def test_negatives_option_switches_to_the_team_items(patched_pool, pool_runs, pool_papers, pool_items):
    out = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(pool_runs.dir / "pool_measure"), split_tag="pool", grid=GRID)
    card = runs.read_run_card(out)
    assert card["settings"]["negatives"] == "measure_items"
    recs = load_build_false_lists(out)
    assert list(recs) == [p["paper_id"] for p in pool_papers[:POOL_N_BUILD]]
    for pid, r in recs.items():
        it = pool_items[pid]
        assert r["lists"] == it["options"][1:] and r["sources"] == it["false_sources"] and r["over_cap"] == it["over_cap"]
    with pytest.raises(runs.RunConfigError, match="negatives"):                           # another option is another run
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(pool_runs.dir / "pool_measure"), split_tag="pool", grid=POOL_GRID)


def test_run_vectors_resumes_and_compares_with_another_run(patched, toy_runs):
    first = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    before = load_collected(diffs_file(first, "c1"))["diff"].clone()
    again = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    assert torch.equal(load_collected(diffs_file(again, "c1"))["diff"], before)                # nothing recomputed
    second = pipeline.run_vectors("c2", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c2"), split_tag="toy", grid=GRID,
                                  compare_runs=[str(first)])
    c = pd.read_csv(second / CHECKS_FILE)
    assert set(c[c["check"] == "cosine_methods"]["other"]) == {f"{first}:{a}" for a in ("mean", "wmean", "median", "pca")}
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_vectors("c2", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)


def test_run_vectors_stops_before_loading_on_a_bad_upstream(toy_runs, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="toy", label_run=str(toy_runs.dir / "no_such_run"))
    with pytest.raises(ValueError, match="negatives"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="toy", grid={"negatives": "nope"})
    monkeypatch.setattr(pipeline, "load_mc_team", lambda: {})
    with pytest.raises(runs.UpstreamError, match="mc_team.jsonl is empty"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="toy")
    with pytest.raises(ValueError, match="unknown vector method"):
        pipeline.run_vectors("one_swap", model="qwen3-0.6b", split_tag="toy")


def test_the_model_identity_is_in_the_settings_and_another_one_is_refused(patched, toy_runs, tiny_model, tokenizer, monkeypatch):
    """A later segment loaded with other weights or another chat template must not continue the run."""
    import elm.llm.loading
    out = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "ident"), split_tag="toy", grid=GRID)
    settings = runs.read_run_card(out)["settings"]
    assert {k: settings[k] for k in ("model_revision", "chat_template_sha256")} == elm.llm.loading.model_identity(tiny_model, tokenizer)
    monkeypatch.setattr(elm.llm.loading, "model_identity", lambda m, t: {"model_revision": None, "chat_template_sha256": "0" * 64})
    with pytest.raises(runs.RunConfigError, match="chat_template_sha256"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "ident"), split_tag="toy", grid=GRID)
