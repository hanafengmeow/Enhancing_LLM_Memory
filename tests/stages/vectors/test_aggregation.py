"""The four aggregations and the label-shuffled controls (elm.stages.vectors.aggregation) on toy differences."""

import math

import pytest

torch = pytest.importorskip("torch")

from elm.common.config import load_config  # noqa: E402
from elm.stages.vectors import aggregation as agg  # noqa: E402

WMEAN = {"taus": load_config()["vectors"]["wmean_taus"], "min_share": load_config()["vectors"]["wmean_min_share"]}


@pytest.fixture()
def diffs():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 8, generator=g)                                       # 2 layers, d = 8
    return (base[None] + 0.1 * torch.randn(20, 2, 8, generator=g)).to(torch.bfloat16)   # 20 papers, stored dtype


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def test_aggregate_gives_every_vector_with_its_natural_norm(diffs):
    out = agg.aggregate(diffs, margins=[-1.0] * 20, **WMEAN)
    assert list(out) == ["mean", "wmean", "median", "pca"]
    for a in out.values():
        assert a["vector"].shape == (2, 8) and a["natural_norm"].shape == (2,) and a["vector"].dtype == torch.float32
        assert torch.allclose(a["vector"].norm(dim=-1), a["natural_norm"], atol=1e-5)
    assert torch.allclose(out["mean"]["vector"], diffs.float().mean(0), atol=1e-6)          # float32 accumulation
    assert torch.allclose(out["wmean"]["vector"], out["mean"]["vector"], atol=1e-5)         # equal margins = the mean
    assert out["wmean"]["tau"] == 0.5 and out["wmean"]["n_eff"] == pytest.approx(20) and out["wmean"]["n_missing"] == 0
    with pytest.raises(ValueError, match="unknown"):
        agg.aggregate(diffs, which=["mode"])
    with pytest.raises(ValueError, match="wmean_taus"):                                    # no code default: base.yaml's rule
        agg.aggregate(diffs, which=["wmean"], margins=[-1.0] * 20)
    assert list(agg.aggregate(diffs, which=["mean"])) == ["mean"]                           # the others need no rule


def test_wmean_weights_choose_the_smallest_tau_keeping_half_the_papers():
    # base.yaml: plan v3 section 6.2's 0.5, 1, 2, and 4, 8, 16 since 2026-10-18 (the build margins of split v3 have sd
    # 5.7: with 0.5-2 the wmean of 3,446 papers rested on 5.5 of them; tau 8 keeps 57%)
    assert WMEAN == {"taus": [0.5, 1, 2, 4, 8, 16], "min_share": 0.5}
    w = agg.wmean_weights([0.0, -2.0, -2.0, -2.0], **WMEAN)
    assert w["tau"] == 2.0 and w["weights"][0] == pytest.approx(1.0) and w["n_eff"] >= 2    # 0.5 and 1 leave too few
    w = agg.wmean_weights([0.0, -4.0, -4.0, -4.0], **WMEAN)
    assert w["tau"] == 4.0 and w["n_eff"] >= 2                         # tau 2 leaves 1.9 papers: the old taus stopped there
    # none keeps half (tau 16 keeps 1.52 of 4 papers): refused with the share each tau keeps, never the largest tau
    # silently (review of 2026-10-21, finding 4; the finished runs are unaffected: their tau 8 kept 57%)
    with pytest.raises(agg.WmeanTauError, match=r"keeps 50% of the 4 papers .*tau 0\.5: 25\.0%.*tau 16: 38\.1%"):
        agg.wmean_weights([0.0, -40.0, -40.0, -40.0], **WMEAN)
    with pytest.raises(agg.WmeanTauError):
        agg.aggregate(torch.randn(4, 1, 3), which=["wmean"], margins=[0.0, -40.0, -40.0, -40.0], **WMEAN)
    w = agg.wmean_weights([0.0, -0.1, None, float("nan")], **WMEAN)
    assert w["tau"] == 0.5 and w["n_missing"] == 2 and w["weights"][2] == pytest.approx(w["weights"][3])   # the median margin
    assert agg.wmean_weights([None, None], taus=[0.5], min_share=0.5)["tau"] is None      # no margin at all: equal weights
    assert agg.wmean_weights([0.0, -2.0, -2.0, -2.0], taus=[0.5, 1, 2], min_share=0.3)["tau"] == 1.0    # the share is the setting
    out = agg.aggregate(torch.randn(4, 1, 3), which=["wmean"], margins=None, **WMEAN)
    assert out["wmean"]["n_missing"] == 4


def test_median_is_the_true_median_for_even_counts():
    x = torch.tensor([[[1.0, 10.0]], [[2.0, 20.0]], [[3.0, 30.0]], [[4.0, 40.0]]])          # 4 papers, 1 layer, d = 2
    assert torch.equal(agg.median_vector(x), torch.tensor([[2.5, 25.0]]))
    assert torch.equal(agg.median_vector(x[:3]), torch.tensor([[2.0, 20.0]]))


def test_pca_is_centred_and_finds_the_axis_of_variation_not_the_shared_mean():
    """Differences = a shared vector + noise along one axis: centred PCA returns that axis, not the shared
    vector; without centring the first singular vector would be the mean again."""
    g = torch.Generator().manual_seed(1)
    shared, axis = torch.tensor([3.0, 0, 0, 0]), torch.tensor([0, 1.0, 0, 0])
    coeff = torch.randn(60, generator=g)
    x = (shared + coeff[:, None] * axis + 0.02 * torch.randn(60, 4, generator=g))[:, None, :]   # [60 papers, 1 layer, 4]
    mean = agg.mean_vector(x)
    pc, nat = agg.pca_vector(x, mean)
    assert abs(_cos(pc[0], axis)) > 0.9 and abs(_cos(pc[0], shared)) < 0.5
    assert pc[0].norm() == pytest.approx(1.0, abs=1e-5) and torch.dot(pc[0], mean[0]) >= 0   # unit, sign agrees with the mean
    assert nat[0] == pytest.approx(float((x[:, 0, :] @ pc[0]).abs().mean()))                # the mean absolute projection
    assert torch.equal(pc, agg.pca_vector(x, mean)[0])                                      # nothing random
    unit = x[:, 0, :] / x[:, 0, :].norm(dim=-1, keepdim=True)
    uncentred = torch.linalg.svd(unit, full_matrices=False).Vh[0]
    assert abs(_cos(uncentred, shared)) > 0.9                                               # what the old PCA returned
    out = agg.aggregate(x, which=["pca"])["pca"]
    assert torch.allclose(out["vector"], pc * nat[:, None]) and out["centred"] is True and "pca_seed" not in out
    one = agg.pca_vector(x[:1], agg.mean_vector(x[:1]))[0]                                  # one paper: the mean's direction
    assert _cos(one[0], x[0, 0]) == pytest.approx(1.0, abs=1e-5)


def test_shuffled_controls_lose_the_real_direction():
    """Plan v3 section 1.6 (user, 2026-10-14, audit STE-F1): every build paper's difference shares the real
    direction (per-paper cosine with it about 0.45 here, the audit's simulation), so a sign-flipped mean
    keeps (sum of the signs / n) times the real mean and points partly along it; the stored control has
    that component removed: its cosine with the real mean vector is 0 at every layer, the rest unchanged."""
    g = torch.Generator().manual_seed(3)
    shared = torch.randn(2, 64, generator=g)
    noise = torch.randn(30, 2, 64, generator=g) * shared.norm(dim=-1, keepdim=True) / 8 * 1.98   # per-paper cosine ~ 0.45
    diffs = (shared[None] + noise).to(torch.bfloat16)
    per_paper = torch.nn.functional.cosine_similarity(diffs.float(), shared[None].expand_as(diffs.float()), dim=-1)
    assert 0.35 < float(per_paper.mean()) < 0.55
    real = agg.mean_vector(diffs)
    sh = agg.shuffled_vectors(diffs, range(1, 21), real)
    before = []
    for seed, s in sh.items():
        raw = agg.signed_mean(diffs, s["signs"])
        unit = real / real.norm(dim=-1, keepdim=True)
        assert torch.allclose(s["vector"], raw - (raw * unit).sum(-1, keepdim=True) * unit, atol=1e-6)
        assert torch.allclose(s["natural_norm"], s["vector"].norm(dim=-1)) and torch.equal(s["signs"], agg.flip_signs(30, seed))
        for L in range(2):
            before.append(abs(_cos(raw[L], real[L])))
            assert abs(_cos(s["vector"][L], real[L])) < 1e-5                            # after the removal: orthogonal
    assert max(before) > 0.3                                                            # what the removal takes away
    assert torch.equal(agg.shuffled_vectors(diffs, [5], real)[5]["vector"], sh[5]["vector"])   # seeded
    one = agg.shuffled_vectors(diffs[:1], [1], agg.mean_vector(diffs[:1]))[1]           # one paper: nothing is left
    assert float(one["natural_norm"].max()) < 1e-4


def test_without_direction_keeps_a_layer_with_no_direction():
    v = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    out = agg.without_direction(v, d)
    assert torch.equal(out, torch.tensor([[0.0, 2.0], [3.0, 4.0]]))


def test_shuffled_vectors_flip_signs_with_the_seed(diffs):
    signs = agg.flip_signs(20, seed=7)
    assert set(signs.tolist()) <= {-1.0, 1.0} and torch.equal(signs, agg.flip_signs(20, seed=7))
    assert not torch.equal(signs, agg.flip_signs(20, seed=8))
    sh = agg.shuffled_vectors(diffs, [1, 2], agg.mean_vector(diffs))
    assert list(sh) == [1, 2] and sh[1]["vector"].shape == (2, 8)
    assert sh[1]["natural_norm"][0] < agg.norms(agg.mean_vector(diffs))[0]                  # no shared direction: shorter
    assert math.isfinite(float(sh[2]["natural_norm"].sum()))
