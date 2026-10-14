"""The four aggregations and the shuffled option (elm.stages.vectors.methods.aggregation) on toy differences."""

import math

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors.methods import aggregation as agg  # noqa: E402


@pytest.fixture()
def diffs():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 8, generator=g)                                       # 2 layers, d = 8
    return (base[None] + 0.1 * torch.randn(20, 2, 8, generator=g)).to(torch.bfloat16)   # 20 papers, stored dtype


def test_aggregate_gives_every_vector_with_its_natural_norm(diffs):
    out = agg.aggregate(diffs, margins=[-1.0] * 20)
    assert list(out) == ["mean", "wmean", "median", "pca"]
    for a in out.values():
        assert a["vector"].shape == (2, 8) and a["natural_norm"].shape == (2,) and a["vector"].dtype == torch.float32
        assert torch.allclose(a["vector"].norm(dim=-1), a["natural_norm"], atol=1e-5)
    assert torch.allclose(out["mean"]["vector"], diffs.float().mean(0), atol=1e-6)          # float32 accumulation
    assert torch.allclose(out["wmean"]["vector"], out["mean"]["vector"], atol=1e-5)         # equal margins = the mean
    assert out["wmean"]["tau"] == 0.5 and out["wmean"]["n_eff"] == pytest.approx(20) and out["wmean"]["n_missing"] == 0
    with pytest.raises(ValueError, match="unknown"):
        agg.aggregate(diffs, which=["mode"])


def test_wmean_weights_choose_the_smallest_tau_keeping_half_the_papers():
    w = agg.wmean_weights([0.0, -2.0, -2.0, -2.0], taus=[0.5, 1, 2])
    assert w["tau"] == 2.0 and w["weights"][0] == pytest.approx(1.0) and w["n_eff"] >= 2    # 0.5 and 1 leave too few
    w = agg.wmean_weights([0.0, -4.0, -4.0, -4.0], taus=[0.5, 1, 2])
    assert w["tau"] == 2.0 and w["n_eff"] < 2                                                # none keeps half: the largest tau
    w = agg.wmean_weights([0.0, -0.1, None, float("nan")], taus=[0.5, 1, 2])
    assert w["tau"] == 0.5 and w["n_missing"] == 2 and w["weights"][2] == pytest.approx(w["weights"][3])   # the median margin
    assert agg.wmean_weights([None, None], taus=[0.5])["tau"] is None                     # no margin at all: equal weights
    out = agg.aggregate(torch.randn(4, 1, 3), which=["wmean"], margins=None)
    assert out["wmean"]["n_missing"] == 4


def test_median_is_the_true_median_for_even_counts():
    x = torch.tensor([[[1.0, 10.0]], [[2.0, 20.0]], [[3.0, 30.0]], [[4.0, 40.0]]])          # 4 papers, 1 layer, d = 2
    assert torch.equal(agg.median_vector(x), torch.tensor([[2.5, 25.0]]))
    assert torch.equal(agg.median_vector(x[:3]), torch.tensor([[2.0, 20.0]]))


def test_pca_is_unit_sign_aligned_and_reproducible():
    g = torch.Generator().manual_seed(1)
    direction = torch.tensor([1.0, 0, 0, 0])
    coeff = torch.randn(50, generator=g) * 3
    x = (coeff[:, None] * direction + 0.05 * torch.randn(50, 4, generator=g) + torch.tensor([0.5, 0, 0, 0]))[:, None, :]
    mean = agg.mean_vector(x)
    pc, nat = agg.pca_vector(x, mean, seed=3)
    assert abs(pc[0, 0]) > 0.99 and pc[0].norm() == pytest.approx(1.0, abs=1e-5) and torch.dot(pc[0], mean[0]) > 0
    assert nat[0] == pytest.approx(float((x[:, 0, :] @ pc[0]).abs().mean()))                # the mean absolute projection
    assert torch.equal(pc, agg.pca_vector(x, mean, seed=3)[0])
    out = agg.aggregate(x, which=["pca"], seed=3)["pca"]
    assert torch.allclose(out["vector"], pc * nat[:, None]) and out["pca_seed"] == 3


def test_shuffled_vectors_flip_signs_with_the_seed(diffs):
    signs = agg.flip_signs(20, seed=7)
    assert set(signs.tolist()) <= {-1.0, 1.0} and torch.equal(signs, agg.flip_signs(20, seed=7))
    assert not torch.equal(signs, agg.flip_signs(20, seed=8))
    sh = agg.shuffled_vectors(diffs, [1, 2])
    assert list(sh) == [1, 2] and sh[1]["vector"].shape == (2, 8)
    assert torch.allclose(sh[1]["vector"], agg.signed_mean(diffs, sh[1]["signs"]))
    assert sh[1]["natural_norm"][0] < agg.norms(agg.mean_vector(diffs))[0]                  # no shared direction: shorter
    assert math.isfinite(float(sh[2]["natural_norm"].sum()))
