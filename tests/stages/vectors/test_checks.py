"""The CPU checks of a vectors run (elm.stages.vectors.checks) on toy differences and states."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import aggregation as agg  # noqa: E402
from elm.stages.vectors import checks  # noqa: E402
from elm.stages.vectors.results import CHECK_COLUMNS, REAL, SHUFFLED  # noqa: E402


@pytest.fixture()
def toy():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 8, generator=g)
    diffs = (base[None] + 0.2 * torch.randn(30, 2, 8, generator=g)).to(torch.bfloat16)   # a shared direction
    unit = base / base.norm(dim=-1, keepdim=True)
    shuffled = agg.shuffled_vectors(diffs, [1], agg.mean_vector(diffs))[1]
    vectors = [{"vector": unit, "aggregation": "mean", "kind": REAL, "seed": 0},
               {"vector": -unit, "aggregation": "pca", "kind": REAL, "seed": 0},
               {"vector": shuffled["vector"] / shuffled["natural_norm"][:, None], "aggregation": "mean", "kind": SHUFFLED,
                "seed": 1, "signs": shuffled["signs"].tolist()}]
    pos = (base[None] + 0.1 * torch.randn(6, 2, 8, generator=g)).to(torch.bfloat16)
    states = {"paper_ids": [f"t{i}" for i in range(6)], "groups": ["target"] * 4 + ["control"] * 2, "pos": pos,
              "neg": torch.zeros(6, 2, 8, dtype=torch.bfloat16)}
    return diffs, vectors, states, unit


def test_cosine_split_half_and_separation(toy):
    diffs, vectors, states, unit = toy
    assert torch.allclose(checks.cosine(unit, unit), torch.ones(2), atol=1e-6)
    assert torch.allclose(checks.cosine(unit, -unit), -torch.ones(2), atol=1e-6)
    real = checks.split_half(diffs, "mean", None, n_repeats=5, seed=1)
    null = checks.split_half(diffs, "mean", None, n_repeats=5, seed=1, shuffled=True)
    assert real.shape == null.shape == (5, 2) and (real.mean(0) > 0.9).all() and (null.mean(0).abs() < 0.9).all()
    assert torch.equal(real, checks.split_half(diffs, "mean", None, n_repeats=5, seed=1))      # seeded
    rate = checks.separation_rate(states["pos"], states["neg"], unit)
    assert torch.equal(rate, torch.ones(2)) and torch.equal(checks.separation_rate(states["pos"], states["neg"], -unit), torch.zeros(2))
    with pytest.raises(ValueError, match="wmean"):                                             # wmean needs base.yaml's rule
        checks.split_half(diffs, "wmean", [-1.0] * 30, n_repeats=2, seed=1)
    w = checks.split_half(diffs, "wmean", [-1.0] * 30, n_repeats=2, seed=1, taus=[0.5, 1, 2], min_share=0.5)
    assert torch.allclose(w, checks.split_half(diffs, "mean", None, n_repeats=2, seed=1), atol=1e-5)   # equal margins: the mean


def test_top_bins_cosine(toy):
    diffs, _, _, _ = toy
    bins = ["4097+"] * 10 + ["0-2"] * 20
    value, n = checks.top_bins_cosine(diffs, bins, ["2049-4096", "4097+"])
    assert n == 10 and value.shape == (2,) and (value > 0.9).all()                    # the same shared direction in both
    assert torch.allclose(value, checks.cosine(checks.unit_vector(diffs[:10], "mean", None), checks.unit_vector(diffs, "mean", None)))
    none, n0 = checks.top_bins_cosine(diffs, bins, ["513-1024"])
    assert n0 == 0 and torch.isnan(none).all()


def test_shuffled_controls_are_recorded_before_and_after_the_removal(toy):
    """Plan v3 section 6.3: the cosine of every label-shuffled vector with the real mean vector, per layer,
    before (the flipped mean as drawn: here the 30 differences share one direction, so it leans on it) and
    after (the stored control: 0)."""
    diffs, vectors, _, _ = toy
    rows = checks.shuffled_real_rows("c1", diffs, vectors)
    assert [(r["subset"], r["layer"]) for r in rows] == [("before", 0), ("before", 1), ("after", 0), ("after", 1)]
    assert all(r["check"] == "cosine_shuffled_real" and r["kind"] == SHUFFLED and r["seed"] == 1 and r["other"] == "mean"
               and r["n"] == 30 for r in rows)
    before = checks.cosine(agg.signed_mean(diffs, torch.tensor(vectors[2]["signs"])), agg.mean_vector(diffs))
    assert [r["value"] for r in rows[:2]] == pytest.approx(before.tolist(), abs=1e-6) and before.abs().min() > 0.05
    assert all(abs(r["value"]) < 1e-5 for r in rows[2:])


def test_cosines_across_layers():
    v = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])                            # 3 layers, turning by 45 degrees per layer
    assert checks.layer_cosines(v).tolist() == pytest.approx([2 ** -0.5, 2 ** -0.5])
    rows = checks.layer_rows("c2", [{"vector": v, "aggregation": "median", "kind": REAL, "seed": 0}], 7)
    assert [(r["layer"], r["other"], r["check"], r["n"]) for r in rows] == [(0, "1", "cosine_layers", 7), (1, "2", "cosine_layers", 7)]


def test_run_checks_table(toy):
    diffs, vectors, states, unit = toy
    strong = [True] * 10 + [False] * 20
    bins = ["4097+"] * 10 + ["0-2"] * 20
    t = checks.run_checks("c1", diffs, [-1.0] * 30, strong, states, vectors, n_repeats=3, seed=42,
                          aggregations=["mean", "pca"], others=[("vectors/open_answer/x", vectors[:1])],
                          bins=bins, top_bins=["2049-4096", "4097+"])
    assert tuple(t.columns) == CHECK_COLUMNS and set(t["layer"]) == {0, 1}
    by = t.groupby(["check", "kind", "subset", "other"]).size().to_dict()
    assert by[("cosine_top_bins", REAL, "top_bins", "2049-4096,4097+")] == 2
    top = t[t["check"] == "cosine_top_bins"]
    assert (top["n"] == 10).all() and (top["value"] > 0.9).all() and (top["aggregation"] == "mean").all()
    assert "cosine_top_bins" not in set(checks.run_checks("c1", diffs, None, None, {}, vectors, 1, 1, aggregations=["mean"])["check"])
    assert by[("split_half", REAL, "all", "")] == 2 * 2 and by[("split_half", SHUFFLED, "all", "")] == 2
    assert by[("split_half", REAL, "strong", "")] == 2 and by[("split_half", SHUFFLED, "strong", "")] == 2
    assert by[("separation", REAL, "tune_target", "")] == 2 * 2 and by[("separation", SHUFFLED, "tune_control", "")] == 2
    assert by[("separation", REAL, "tune_target", "strong")] == 2
    assert by[("cosine_aggregations", REAL, "", "pca")] == 2 and by[("cosine_methods", REAL, "", "vectors/open_answer/x:mean")] == 2
    assert by[("cosine_shuffled_real", SHUFFLED, "before", "mean")] == 2 and by[("cosine_shuffled_real", SHUFFLED, "after", "mean")] == 2
    assert len(t[t["check"] == "cosine_layers"]) == 3 * 1                                       # every vector, layer 0 against 1
    sep = t[(t["check"] == "separation") & (t["aggregation"] == "mean") & (t["kind"] == REAL) & (t["other"] == "")]
    assert (sep[sep["subset"] == "tune_target"]["value"] == 1.0).all() and (sep["n"].isin([4, 2])).all()
    assert (t[(t["check"] == "cosine_aggregations")]["value"] + 1).abs().max() < 1e-5          # pca = -mean here
    assert t[(t["check"] == "split_half") & (t["kind"] == REAL)]["n"].eq(3).all()
