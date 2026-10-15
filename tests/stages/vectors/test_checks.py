"""The CPU checks of a vectors run (elm.stages.vectors.checks) on toy differences and states, and the proof that the
one-layer-at-a-time implementation (2026-10-15: the 2,840-paper pilot job was killed for memory in the checks)
writes the same checks.csv byte for byte as the implementation before it, kept below as ``old_run_checks``."""

import io

import pandas as pd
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


# ── the implementation before 2026-10-15, as the reference (whole-tensor copies: never used by the code) ──────

def old_unit_vector(diffs, aggregation, margins, taus=None, min_share=None):
    v = agg.aggregate(diffs, which=[aggregation], margins=margins, taus=taus, min_share=min_share)[aggregation]["vector"]
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def old_split_half(diffs, aggregation, margins, n_repeats, seed, shuffled=False, taus=None, min_share=None):
    n, out = diffs.shape[0], []
    for r in range(n_repeats):
        g = torch.Generator().manual_seed(seed * 1000 + r)
        x = diffs
        if shuffled:
            x = diffs * agg.flip_signs(n, seed * 1000 + r).to(diffs.dtype)[:, None, None]
        perm = torch.randperm(n, generator=g)
        a, b = perm[: n // 2], perm[n // 2:]
        if len(a) == 0 or len(b) == 0:
            out.append(torch.full((diffs.shape[1],), float("nan")))
            continue
        m = (lambda idx: [margins[i] for i in idx.tolist()]) if margins is not None else (lambda idx: None)
        out.append(checks.cosine(old_unit_vector(x[a], aggregation, m(a), taus, min_share),
                                 old_unit_vector(x[b], aggregation, m(b), taus, min_share)))
    return torch.stack(out)


def old_separation_rate(pos, neg, vector):
    proj = ((pos.float() - neg.float()) * vector.float()[None]).sum(dim=-1)
    return (proj > 0).float().mean(dim=0)


def old_run_checks(method, diffs, margins, strong, states, vectors, n_repeats, seed, aggregations=agg.AGGREGATIONS,
                   others=(), bins=None, top_bins=(), taus=None, min_share=None):
    rows, n = [], diffs.shape[0]
    R = checks._rows
    if bins is not None and top_bins:
        idx = [i for i, b in enumerate(bins) if b in set(top_bins)]
        values = checks.cosine(agg.mean_vector(diffs[idx]), agg.mean_vector(diffs)) if idx else torch.full((diffs.shape[1],), float("nan"))
        rows += R("cosine_top_bins", method, "mean", REAL, 0, "top_bins", values, len(idx), ",".join(top_bins))
    for a in aggregations:
        rows += R("split_half", method, a, REAL, 0, "all", old_split_half(diffs, a, margins, n_repeats, seed, taus=taus, min_share=min_share).nanmean(dim=0), n_repeats)
    rows += R("split_half", method, "mean", SHUFFLED, 0, "all", old_split_half(diffs, "mean", None, n_repeats, seed, shuffled=True).nanmean(dim=0), n_repeats)
    strong_idx = [i for i, x in enumerate(strong or []) if x]
    if len(strong_idx) >= 2:
        sd = diffs[strong_idx]
        rows += R("split_half", method, "mean", REAL, 0, "strong", old_split_half(sd, "mean", None, n_repeats, seed).nanmean(dim=0), n_repeats)
        rows += R("split_half", method, "mean", SHUFFLED, 0, "strong", old_split_half(sd, "mean", None, n_repeats, seed, shuffled=True).nanmean(dim=0), n_repeats)
    if states and len(states.get("paper_ids", [])):
        groups = states.get("groups") or [None] * len(states["paper_ids"])
        for group, subset in checks.STATE_GROUPS.items():
            idx = [i for i, g in enumerate(groups) if g == group]
            if not idx:
                continue
            pos, neg = states["pos"][idx], states["neg"][idx]
            for v in vectors:
                rows += R("separation", method, v["aggregation"], v["kind"], v["seed"], subset, old_separation_rate(pos, neg, v["vector"]), len(idx))
            if len(strong_idx) >= 2:
                sv = old_unit_vector(diffs[strong_idx], "mean", None)
                rows += R("separation", method, "mean", REAL, 0, subset, old_separation_rate(pos, neg, sv), len(idx), "strong")
    real = {v["aggregation"]: v for v in vectors if v["kind"] == REAL}
    names = [a for a in aggregations if a in real]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows += R("cosine_aggregations", method, a, REAL, 0, "", checks.cosine(real[a]["vector"], real[b]["vector"]), n, b)
    for ref, theirs in others:
        for v in theirs:
            if v["kind"] == REAL and v["aggregation"] in real:
                rows += R("cosine_methods", method, v["aggregation"], REAL, 0, "", checks.cosine(real[v["aggregation"]]["vector"], v["vector"]), n, f"{ref}:{v['aggregation']}")
    real_mean = agg.mean_vector(diffs)
    for v in vectors:
        if v["kind"] == SHUFFLED:
            before = checks.cosine(agg.signed_mean(diffs, torch.as_tensor(v["signs"], dtype=torch.float32)), real_mean)
            rows += R("cosine_shuffled_real", method, "mean", SHUFFLED, v["seed"], "before", before, n, "mean")
            rows += R("cosine_shuffled_real", method, "mean", SHUFFLED, v["seed"], "after", checks.cosine(v["vector"], real_mean), n, "mean")
    rows += checks.layer_rows(method, vectors, n)
    return pd.DataFrame(rows, columns=list(CHECK_COLUMNS))


def test_the_layer_wise_checks_write_the_same_table_as_the_whole_tensor_implementation(toy):
    """Byte for byte, as report.write_table writes it (float_format %.6g), with every check on: strong papers,
    both state groups, a compared run, wmean's rule, and an odd number of papers (median, empty halves) too."""
    diffs, vectors, states, _ = toy
    strong = [True] * 11 + [False] * 19
    bins = ["4097+"] * 10 + ["0-2"] * 20
    kw = dict(aggregations=["mean", "wmean", "median", "pca"], others=[("vectors/open_answer/x", vectors[:1])],
              top_bins=["2049-4096", "4097+"], taus=[0.5, 1, 2], min_share=0.5)
    margins = [-1.0, -0.5, float("nan")] * 10
    for n, vs in ((30, vectors), (29, vectors[:2]), (1, vectors[:2])):           # the shuffled signs belong to all 30 papers
        args = ("c1", diffs[:n], margins[:n], strong[:n] if n > 1 else None, states, vs, 4, 42)
        new = checks.run_checks(*args, bins=bins[:n], **kw)
        old = old_run_checks(*args, bins=bins[:n], **kw)
        a, b = io.StringIO(), io.StringIO()
        new.to_csv(a, index=False, float_format="%.6g")
        old.to_csv(b, index=False, float_format="%.6g")
        assert a.getvalue() == b.getvalue() and len(new) > 0
    # the pieces, as tensors
    assert torch.equal(checks.split_half(diffs, "pca", None, 3, 7), old_split_half(diffs, "pca", None, 3, 7))
    assert torch.equal(checks.split_half(diffs, "median", None, 3, 7, shuffled=True), old_split_half(diffs, "median", None, 3, 7, shuffled=True))
    assert torch.equal(checks.split_half(diffs, "mean", None, 3, 7, idx=list(range(0, 30, 3))), old_split_half(diffs[::3], "mean", None, 3, 7))
    assert torch.equal(checks.unit_vector(diffs, "wmean", margins[:10], [0.5, 1, 2], 0.5, idx=list(range(10))),
                       old_unit_vector(diffs[:10], "wmean", margins[:10], [0.5, 1, 2], 0.5))
    assert torch.equal(checks.separation_rate(states["pos"], states["neg"], vectors[1]["vector"], idx=[0, 2, 5]),
                       old_separation_rate(states["pos"][[0, 2, 5]], states["neg"][[0, 2, 5]], vectors[1]["vector"]))


def test_the_checks_read_one_layer_at_a_time(toy, monkeypatch):
    """No check makes a copy of the whole tensor: every read of the differences or the states goes through
    aggregation.layer_of (one layer in float32), which is counted here, and the big tensors are never cast as a whole."""
    diffs, vectors, states, _ = toy
    reads = []
    real = checks.layer_of
    monkeypatch.setattr(checks, "layer_of", lambda t, L: reads.append((t.shape[0], L)) or real(t, L))
    whole = []
    orig = torch.Tensor.float
    monkeypatch.setattr(torch.Tensor, "float", lambda t: whole.append(tuple(t.shape)) or orig(t) if t.dim() == 3 else orig(t))
    checks.run_checks("c1", diffs, None, [True] * 10 + [False] * 20, states, vectors, 2, 1, aggregations=["mean", "median"],
                      bins=["4097+"] * 30, top_bins=["4097+"])
    assert reads and {L for _, L in reads} == {0, 1} and all(n in (30, 6) for n, _ in reads)
    assert whole == []                                                                        # never the 3-d tensors
