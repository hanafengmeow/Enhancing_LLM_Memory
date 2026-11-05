"""E7 (stages/analysis/direction_cosines.py): the worked example of the module (a bin whose differences point along e1
while the others' point along e0 gives cosine 0 with the rest, the others' cosines and the null's mean follow from the
arithmetic; a true-minus-made-up direction that differs by layer and read position meets the vector of its own layer,
cosine 1 or -1, about 0 under shuffled kinds, the repeat and split_half names left out), the differences read from the
run they came from, the part left out when an input is missing, the skip when an input does not fit, and the pipeline's
checks of the E6 run named."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from elm.stages.analysis import direction_cosines, pipeline
from elm.stages.analysis.inputs import SkipEntry
from elm.stages.analysis.recall_states import measure
from elm.stages.analysis.results import COLUMNS, E7_RECALL_COLUMNS, RECALL, entry_file
from elm.stages.analysis.recall_states.tables import ALL, POS2PLUS
from elm.stages.vectors.results import REAL, diffs_source, load_diffs, load_vectors, save_vector

from .test_vector_states import D, N_LAYERS, vectors_run

E0, E1 = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
N_HEADS = 2


def toy_diffs() -> dict:
    """{paper_id: (group, [N_LAYERS, D] difference)} of the toy papers (conftest.PAPERS): the bins 0-2 and 4097+ along
    e0 (5 papers), the bin 3-4 along e1 (3 papers); groups known (6) and notsure (2)."""
    along = {"p_near": E0, "p_refuse": E0, "p_dflt1": E0, "p_r2": E0, "p_dflt2": E0, "p_cut": E1, "p_empty": E1, "p_second": E1}
    groups = {"p_cut": "notsure", "p_empty": "notsure"}
    return {pid: (groups.get(pid, "known"), [v] * N_LAYERS) for pid, v in along.items()}


def recall_states_run(folder, d=D, n_papers=6, flip=False, model="Qwen/Qwen3-32B", status="complete", entries=("E6",), states=True):
    """A finished E6 run: ``n_papers`` papers x 4 probed names (true at positions 1 and 3, made-up at 2 and 4) plus, in
    paper p0, a ``repeat`` and a ``split_half`` name (positions 5, 6) whose states are 100 x e2 (any code that counts them
    would turn every cosine towards e2). The true-minus-made-up direction is e0 at layer 0 and e1 at layer 1 (true +,
    made-up -), the sign reversed at the read position ``first`` (``flip``: everything the other way round), ``d`` wide,
    plus noise; the names table and both tensor files as measure.save_states writes them."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)
    kinds = [("true", "made-up", "true", "made-up") + (("repeat", "split_half") if p == 0 else ()) for p in range(n_papers)]
    rows = [{"paper_id": f"p{p}", "citation_bin": "0-2", "name_index": i, "position": i + 1, "kind": kind, "retokenised": 0,
             "before_token": ";", "first_token": "X"} for p, ks in enumerate(kinds) for i, kind in enumerate(ks)]
    table = pd.DataFrame(rows)
    sign = np.select([table["kind"] == "true", table["kind"] == "made-up"], [1.0, -1.0], 0.0) * (-1 if flip else 1)
    hidden = rng.normal(scale=0.1, size=(len(table), len(measure.READ_AT), N_LAYERS, d)).astype(np.float32)
    first = list(measure.READ_AT).index(measure.FIRST)
    for L in range(N_LAYERS):
        hidden[:, :, L, L] += sign[:, None]
        hidden[:, first, L, L] -= 2 * sign                  # at the first token the direction points the other way
    left_out = ~table["kind"].isin(("true", "made-up")).to_numpy()
    hidden[left_out, :, :, 2] = 100.0
    n = len(table)
    tensors = {"hidden": torch.tensor(hidden).bfloat16(),
               "attention": torch.zeros(n, len(measure.READ_AT), N_LAYERS, N_HEADS, dtype=torch.bfloat16),
               "lens_rank": torch.ones(n, N_LAYERS, dtype=torch.int32), "lens_logp": torch.zeros(n, N_LAYERS), "entropy": torch.zeros(n, N_LAYERS),
               "paper_ids": table["paper_id"].tolist(), "name_index": table["name_index"].tolist()}
    if states:
        measure.save_states(folder, table, tensors)
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": model, "status": status,
                                                 "settings": {"entries": list(entries)}}))
    return folder


def layered_vectors_run(folder):
    """A vectors run whose real mean vector is e0 at layer 0 and e1 at layer 1 (natural norms 2 and 3): a code that read
    the vector of another layer would get cosine 0 against the toy states."""
    folder.mkdir(parents=True)
    v = torch.zeros(N_LAYERS, D)
    v[0, 0], v[1, 1] = 1, 1
    save_vector(folder, v, torch.tensor([2.0, 3.0]), "c1", REAL, "mean", 0, 3)
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": "Qwen/Qwen3-32B", "status": "complete",
                                                 "settings": {"method": "c1", "diffs_run": None}}))
    return folder


def test_cosine_rows():
    a = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    assert direction_cosines.cosine_rows(a, np.array([1.0, 0.0])).tolist() == [1.0, 0.0, 0.0]
    assert direction_cosines.cosine_rows(a, a).tolist() == [1.0, 1.0, 0.0]


def test_subsets_follow_the_bin_order_then_the_groups(toy_inputs):
    diffs = toy_diffs()
    subsets = direction_cosines.subsets_of(list(diffs), [g for g, _ in diffs.values()], toy_inputs.papers)
    assert [(k, name, int(m.sum())) for k, name, m in subsets] == [
        ("bin", "0-2", 3), ("bin", "3-4", 3), ("bin", "4097+", 2), ("group", "known", 6), ("group", "notsure", 2)]
    with pytest.raises(ValueError, match="not in the papers file"):
        direction_cosines.subsets_of(["p_unknown"], ["known"], toy_inputs.papers)


def test_bin_rows_follow_the_worked_example(toy_inputs, tmp_path):
    """Bin 0-2 (3 papers along e0) against the other 5 (2 along e0, 3 along e1): cosine 2 / sqrt(13); against all 8 (5 e0 + 3
    e1): 5 / sqrt(34). Bin 3-4 (along e1) against the rest (all e0): 0, below its null (random triples have cosine 0 only
    when all three are e1 papers: 1 of 56). The null is drawn once per subset, so every layer shows the same null."""
    run = vectors_run(tmp_path / "vec", ["p_near"], ["known"], [1], diffs=toy_diffs())
    rows, counts = direction_cosines.bin_rows("vec", "vec", direction_cosines.load_diffs(run), toy_inputs.papers, 400,
                                              np.random.default_rng(0), 0.95)
    df = pd.DataFrame(rows)
    assert len(df) == 5 * N_LAYERS and counts["subsets"] == {"bin:0-2": 3, "bin:3-4": 3, "bin:4097+": 2, "group:known": 6, "group:notsure": 2}
    b02 = df[(df.subset == "0-2") & (df.layer == 0)].iloc[0]
    assert b02.cosine_leave_out == pytest.approx(2 / np.sqrt(13)) and b02.cosine_all == pytest.approx(5 / np.sqrt(34))
    assert (b02.n, b02.n_papers, b02.n_null) == (3, 8, 400) and b02.null_low <= b02.null_mean <= b02.null_high
    b34 = df[df.subset == "3-4"]
    assert (b34.cosine_leave_out.abs() < 1e-6).all() and (b34.cosine_leave_out < b34.null_mean).all()
    assert b34.null_mean.nunique() == 1 and b34.null_low.nunique() == 1          # the same draws at every layer
    # the null's mean is the mean leave-out cosine over all 56 triples of the 8 papers (k e0-papers in the triple:
    # cos(k e0 + (3 - k) e1, (5 - k) e0 + k e1)); a null against the mean of all papers would be about 0.3 higher
    from itertools import combinations
    import math
    exact = np.mean([(k * (5 - k) + (3 - k) * k) / math.sqrt((k**2 + (3 - k)**2) * ((5 - k)**2 + k**2))
                     for t in combinations(range(8), 3) for k in [sum(i < 5 for i in t)]])
    against_all = np.mean([(5 * k + 3 * (3 - k)) / math.sqrt((k**2 + (3 - k)**2) * 34)
                           for t in combinations(range(8), 3) for k in [sum(i < 5 for i in t)]])
    assert abs(b34.null_mean.iloc[0] - exact) < 0.03 < abs(b34.null_mean.iloc[0] - against_all)
    known = df[(df.subset == "known") & (df.layer == 1)].iloc[0]                  # 6 papers: 5 e0 + 1 e1, against 2 e1 papers
    assert known.subset_kind == "group" and known.cosine_leave_out == pytest.approx(1 / np.sqrt(26))


def test_recall_rows_point_along_the_vector_of_their_own_layer_and_position(tmp_path):
    """The toy direction is e0 at layer 0 and e1 at layer 1, so cosine about 1 with the layered vector at both layers only
    when each layer's states meet that layer's vector; at the read position ``first`` the direction is reversed (cosine
    about -1); the repeat and split_half names (states 100 x e2) are left out, else every cosine would be near 0."""
    vec = layered_vectors_run(tmp_path / "vec")
    rec = recall_states_run(tmp_path / "rec")
    table, tensors = measure.load_states(rec)
    vectors = load_vectors(vec, kind="real")
    rows, counts = direction_cosines.recall_rows("rec", "vec", vectors, table, tensors["hidden"], 200, np.random.default_rng(0), 0.95)
    df = pd.DataFrame(rows)
    assert len(df) == 2 * 3 * N_LAYERS and set(df.subset) == {ALL, POS2PLUS} and set(df.read_at) == set(measure.READ_AT)
    assert counts[ALL] == {"n_names": 24, "n_true": 12, "n_made_up": 12} and counts[POS2PLUS]["n_true"] == 6
    first = df.read_at == measure.FIRST
    assert (df[~first].cosine > 0.95).all() and (df[first].cosine < -0.95).all()
    # every toy state lies on one axis per layer, so a shuffle's direction is +-that axis: the null's quantiles reach +-1 and
    # only its mean (the signs cancel) is checked
    assert (df.null_mean.abs() < 0.3).all() and ((df.null_low <= df.null_mean) & (df.null_mean <= df.null_high)).all()
    assert (df.direction_norm > 1.8).all() and (df.n_null == 200).all()
    assert df.set_index("layer").natural_norm.to_dict() == {0: 2.0, 1: 3.0}
    flipped = recall_states_run(tmp_path / "flip", flip=True)
    t2, s2 = measure.load_states(flipped)
    rows2, _ = direction_cosines.recall_rows("flip", "vec", vectors, t2, s2["hidden"], 10, np.random.default_rng(0), 0.95)
    assert all((r["cosine"] < -0.95) != (r["read_at"] == measure.FIRST) for r in rows2)
    with pytest.raises(ValueError, match="another model or layer count"):
        wide = recall_states_run(tmp_path / "wide", d=D + 1)
        t3, s3 = measure.load_states(wide)
        direction_cosines.recall_rows("wide", "vec", vectors, t3, s3["hidden"], 10, np.random.default_rng(0), 0.95)


def test_load_diffs_follows_the_run_the_differences_came_from(tmp_path):
    source = vectors_run(tmp_path / "source", ["p_near"], ["known"], [1], diffs=toy_diffs())
    reuser = vectors_run(tmp_path / "reuser", ["p_near"], ["known"], [1])
    card = json.loads((reuser / "run.json").read_text())
    card["settings"]["diffs_run"] = str(source)
    (reuser / "run.json").write_text(json.dumps(card))
    assert diffs_source(reuser) == (source, "c1") and diffs_source(source) == (source, "c1")
    assert load_diffs(reuser)["paper_ids"] == list(toy_diffs()) and direction_cosines.diffs_run_of(str(reuser)).endswith("source")
    assert load_diffs(vectors_run(tmp_path / "none", ["p_near"], ["known"], [1])) == {}
    (reuser / "run.json").write_text(json.dumps({"run_id": "reuser", "settings": {}}))
    with pytest.raises(ValueError, match="no settings.method"):
        diffs_source(reuser)


def test_e7_writes_both_tables_or_the_part_it_can(toy_inputs, tmp_path):
    toy_inputs.settings = {**toy_inputs.settings, "n_bootstrap": 50}
    toy_inputs.vectors_runs = [str(vectors_run(tmp_path / "vec", ["p_near"], ["known"], [1], diffs=toy_diffs()))]
    toy_inputs.recall_states_run = str(recall_states_run(tmp_path / "rec"))
    result = direction_cosines.e7(toy_inputs)
    assert set(result.tables) == {entry_file("E7"), entry_file("E7", RECALL)}
    assert list(result.tables[entry_file("E7")].columns) == list(COLUMNS["E7"])
    assert list(result.tables[entry_file("E7", RECALL)].columns) == list(E7_RECALL_COLUMNS)
    assert result.checks["bins"][toy_inputs.vectors_runs[0]]["n_papers"] == 8 and result.checks["recall"][toy_inputs.vectors_runs[0]]["d"] == D
    both = result.tables[entry_file("E7", RECALL)]
    # the bins part draws from default_rng(bootstrap_seed), as the finished run of 2026-11-05 did (its null columns rebuild)
    direct, _ = direction_cosines.bin_rows(toy_inputs.vectors_runs[0], toy_inputs.vectors_runs[0], load_diffs(toy_inputs.vectors_runs[0]), toy_inputs.papers,
                                           50, np.random.default_rng(int(toy_inputs.settings["bootstrap_seed"])), float(toy_inputs.settings["ci_level"]))
    assert result.tables[entry_file("E7")].to_csv(index=False) == pd.DataFrame(direct).to_csv(index=False)
    # no differences file: the recall part alone, with the same null draws as when both parts ran
    toy_inputs.vectors_runs = [str(vectors_run(tmp_path / "nodiffs", ["p_near"], ["known"], [1]))]
    alone = direction_cosines.e7(toy_inputs)
    assert set(alone.tables) == {entry_file("E7", RECALL)} and "not here" in alone.checks["bins"][toy_inputs.vectors_runs[0]]
    assert alone.tables[entry_file("E7", RECALL)].null_mean.tolist() == both.null_mean.tolist()
    # no E6 run: the bins alone, the reason noted
    toy_inputs.vectors_runs = [str(tmp_path / "vec")]
    toy_inputs.recall_states_run = None
    toy_inputs.missing[direction_cosines.RECALL_STATES] = "no recall_states_run named"
    result = direction_cosines.e7(toy_inputs)
    assert set(result.tables) == {entry_file("E7")} and result.checks["recall"] == "no recall_states_run named"
    # neither input: nothing to compute
    toy_inputs.vectors_runs = [str(tmp_path / "nodiffs")]
    with pytest.raises(SkipEntry, match="neither part"):
        direction_cosines.e7(toy_inputs)
    toy_inputs.vectors_runs = []
    with pytest.raises(SkipEntry, match="no vectors run named"):
        direction_cosines.e7(toy_inputs)


def test_an_input_that_does_not_fit_skips_the_entry_not_one_table(toy_inputs, tmp_path):
    toy_inputs.settings = {**toy_inputs.settings, "n_bootstrap": 10}
    diffs = {**toy_diffs(), "p_unknown": ("known", [E0] * N_LAYERS)}          # a paper of another papers file
    toy_inputs.vectors_runs = [str(vectors_run(tmp_path / "vec", ["p_near"], ["known"], [1], diffs=diffs))]
    toy_inputs.recall_states_run = str(recall_states_run(tmp_path / "rec"))
    with pytest.raises(SkipEntry, match="not in the papers file"):
        direction_cosines.e7(toy_inputs)
    toy_inputs.vectors_runs = [str(vectors_run(tmp_path / "vec2", ["p_near"], ["known"], [1], diffs=toy_diffs()))]
    toy_inputs.recall_states_run = str(recall_states_run(tmp_path / "wide", d=D + 1))   # states of another width
    with pytest.raises(SkipEntry, match="another model or layer count"):
        direction_cosines.e7(toy_inputs)


def test_the_pipeline_checks_the_e6_run(tmp_path):
    ok = recall_states_run(tmp_path / "ok")
    assert pipeline.check_recall_states_run(str(ok), "Qwen/Qwen3-32B")[1] is None
    assert pipeline.check_recall_states_run(None, "Qwen/Qwen3-32B") == (None, "no recall_states_run named")
    _, why = pipeline.check_recall_states_run(str(recall_states_run(tmp_path / "started", status="started")), "Qwen/Qwen3-32B")
    assert "not complete" in why
    _, why = pipeline.check_recall_states_run(str(recall_states_run(tmp_path / "other", model="Qwen/Qwen3-0.6B")), "Qwen/Qwen3-32B")
    assert "0.6B" in why
    _, why = pipeline.check_recall_states_run(str(recall_states_run(tmp_path / "e4", entries=("E4",))), "Qwen/Qwen3-32B")
    assert "holds no recall states" in why
    _, why = pipeline.check_recall_states_run(str(recall_states_run(tmp_path / "nostates", states=False)), "Qwen/Qwen3-32B")
    assert "holds no states here" in why
