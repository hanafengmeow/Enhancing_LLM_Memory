"""The CPU checks of a vectors run (elm.stages.vectors.checks) on toy differences and states."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import checks  # noqa: E402
from elm.stages.vectors.results import CHECK_COLUMNS, REAL, SHUFFLED  # noqa: E402


@pytest.fixture()
def toy():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 8, generator=g)
    diffs = (base[None] + 0.2 * torch.randn(30, 2, 8, generator=g)).to(torch.bfloat16)   # a shared direction
    unit = base / base.norm(dim=-1, keepdim=True)
    vectors = [{"vector": unit, "aggregation": "mean", "kind": REAL, "seed": 0},
               {"vector": -unit, "aggregation": "pca", "kind": REAL, "seed": 0},
               {"vector": torch.randn(2, 8, generator=g), "aggregation": "mean", "kind": SHUFFLED, "seed": 1}]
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


def test_top_bins_cosine(toy):
    diffs, _, _, _ = toy
    bins = ["4097+"] * 10 + ["0-2"] * 20
    value, n = checks.top_bins_cosine(diffs, bins, ["2049-4096", "4097+"])
    assert n == 10 and value.shape == (2,) and (value > 0.9).all()                    # the same shared direction in both
    assert torch.allclose(value, checks.cosine(checks.unit_vector(diffs[:10], "mean", None), checks.unit_vector(diffs, "mean", None)))
    none, n0 = checks.top_bins_cosine(diffs, bins, ["513-1024"])
    assert n0 == 0 and torch.isnan(none).all()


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
    sep = t[(t["check"] == "separation") & (t["aggregation"] == "mean") & (t["kind"] == REAL) & (t["other"] == "")]
    assert (sep[sep["subset"] == "tune_target"]["value"] == 1.0).all() and (sep["n"].isin([4, 2])).all()
    assert (t[(t["check"] == "cosine_aggregations")]["value"] + 1).abs().max() < 1e-5          # pca = -mean here
    assert t[(t["check"] == "split_half") & (t["kind"] == REAL)]["n"].eq(3).all()
