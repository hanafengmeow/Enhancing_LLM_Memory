"""E7 (stages/analysis/direction_cosines.py): the worked example of the module (a bin whose differences point along e1
while the others' point along e0 gives cosine 0 with the rest, the others' cosines follow from the arithmetic; the
true-minus-made-up direction of toy states along e0 gives cosine 1 with the mean vector e0 and about 0 under shuffled
kinds), the parts left out when an input is missing, the refusal of states of another width, and the pipeline's checks
of the E6 run named."""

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
    """A finished E6 run: ``n_papers`` papers x 4 names (true at positions 1 and 3, made-up at 2 and 4); every true
    name's hidden state is +e0 plus noise, every made-up name's -e0 plus noise, at every read position and layer
    (``flip``: the other way round), ``d`` wide; the names table and both tensor files as measure.save_states writes them."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = [{"paper_id": f"p{p}", "citation_bin": "0-2", "name_index": i, "position": i + 1, "kind": kind, "retokenised": 0,
             "before_token": ";", "first_token": "X"} for p in range(n_papers) for i, kind in enumerate(("true", "made-up", "true", "made-up"))]
    table = pd.DataFrame(rows)
    y = np.where(table["kind"] == "true", 1.0, -1.0) * (-1 if flip else 1)
    hidden = rng.normal(scale=0.1, size=(len(table), len(measure.READ_AT), N_LAYERS, d)).astype(np.float32)
    hidden[:, :, :, 0] += y[:, None, None]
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
    known = df[(df.subset == "known") & (df.layer == 1)].iloc[0]                  # 6 papers: 5 e0 + 1 e1, against 2 e1 papers
    assert known.subset_kind == "group" and known.cosine_leave_out == pytest.approx(1 / np.sqrt(26))


def test_recall_rows_point_along_the_mean_vector_and_the_null_does_not(tmp_path):
    vec = vectors_run(tmp_path / "vec", ["p_near"], ["known"], [1])
    rec = recall_states_run(tmp_path / "rec")
    table, tensors = measure.load_states(rec)
    vectors = direction_cosines.load_vectors(vec, kind="real")
    rows, counts = direction_cosines.recall_rows("rec", "vec", vectors, table, tensors["hidden"], 200, np.random.default_rng(0), 0.95)
    df = pd.DataFrame(rows)
    assert len(df) == 2 * 3 * N_LAYERS * 1 and set(df.subset) == {ALL, POS2PLUS} and set(df.read_at) == set(measure.READ_AT)
    assert counts[ALL] == {"n_names": 24, "n_true": 12, "n_made_up": 12} and counts[POS2PLUS]["n_true"] == 6
    assert (df.cosine > 0.95).all() and (df.null_mean.abs() < 0.3).all() and (df.null_high < df.cosine).all()
    assert (df.direction_norm > 1.8).all() and (df.natural_norm == 1).all() and (df.n_null == 200).all()
    flipped = recall_states_run(tmp_path / "flip", flip=True)
    t2, s2 = measure.load_states(flipped)
    rows2, _ = direction_cosines.recall_rows("flip", "vec", vectors, t2, s2["hidden"], 10, np.random.default_rng(0), 0.95)
    assert all(r["cosine"] < -0.95 for r in rows2)
    with pytest.raises(ValueError, match="another model or layer count"):
        wide = recall_states_run(tmp_path / "wide", d=D + 1)
        t3, s3 = measure.load_states(wide)
        direction_cosines.recall_rows("wide", "vec", vectors, t3, s3["hidden"], 10, np.random.default_rng(0), 0.95)


def test_e7_writes_both_tables_or_the_part_it_can(toy_inputs, tmp_path):
    toy_inputs.settings = {**toy_inputs.settings, "n_bootstrap": 50}
    toy_inputs.vectors_runs = [str(vectors_run(tmp_path / "vec", ["p_near"], ["known"], [1], diffs=toy_diffs()))]
    toy_inputs.recall_states_run = str(recall_states_run(tmp_path / "rec"))
    result = direction_cosines.e7(toy_inputs)
    assert set(result.tables) == {entry_file("E7"), entry_file("E7", RECALL)}
    assert list(result.tables[entry_file("E7")].columns) == list(COLUMNS["E7"])
    assert list(result.tables[entry_file("E7", RECALL)].columns) == list(E7_RECALL_COLUMNS)
    assert result.checks["bins"][toy_inputs.vectors_runs[0]]["n_papers"] == 8 and result.checks["recall"][toy_inputs.vectors_runs[0]]["d"] == D
    # no E6 run: the bins alone, the reason noted
    toy_inputs.recall_states_run = None
    toy_inputs.missing[direction_cosines.RECALL_STATES] = "no recall_states_run named"
    result = direction_cosines.e7(toy_inputs)
    assert set(result.tables) == {entry_file("E7")} and result.checks["recall"] == "no recall_states_run named"
    # no differences file either: nothing to compute
    toy_inputs.vectors_runs = [str(vectors_run(tmp_path / "nodiffs", ["p_near"], ["known"], [1]))]
    with pytest.raises(SkipEntry, match="neither part"):
        direction_cosines.e7(toy_inputs)
    toy_inputs.vectors_runs = []
    with pytest.raises(SkipEntry, match="no vectors run named"):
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
