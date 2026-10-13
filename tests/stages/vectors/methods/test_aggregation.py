"""Aggregation of diffs into vectors (elm.stages.vectors.methods.aggregation)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors.methods import aggregation as vectors  # noqa: E402


@pytest.fixture()
def diffs():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 8, generator=g)                       # 2 layers, d = 8
    return base[None] + 0.1 * torch.randn(20, 2, 8, generator=g)   # 20 papers around the same direction


def test_aggregate_shapes_and_mean(diffs):
    out = vectors.aggregate(diffs)
    assert set(out) == {"mean", "wmean", "median", "pca"}
    assert all(v.shape == (2, 8) for v in out.values())
    assert torch.allclose(out["mean"], diffs.mean(0))
    assert torch.allclose(out["wmean"], out["mean"], atol=1e-6)          # equal weights = mean
    assert torch.allclose(out["median"], diffs.median(0).values)


def test_weighted_mean_follows_the_weights(diffs):
    w = torch.zeros(20)
    w[3] = 1.0
    out = vectors.aggregate(diffs, weights=w, which=["wmean"])
    assert torch.allclose(out["wmean"], diffs[3])


def test_weights_from_margins():
    w = vectors.weights_from_margins(["a", "b", "c"], {"a": -1.0, "b": 0.0})
    assert w[1] == pytest.approx(1.0) and w[0] == pytest.approx(torch.exp(torch.tensor(-1.0)).item())
    assert w[2] == pytest.approx(1.0)                      # unknown margin -> 0 -> weight 1 (max)
    assert torch.equal(vectors.weights_from_margins(["a", "b"], None), torch.ones(2))


def test_pca_is_sign_aligned_and_scaled_to_the_mean():
    g = torch.Generator().manual_seed(1)
    direction = torch.tensor([1.0, 0, 0, 0])
    coeff = torch.randn(50, generator=g) * 3                   # big spread along x ...
    x = coeff[:, None] * direction + 0.05 * torch.randn(50, 4, generator=g) + torch.tensor([0.5, 0, 0, 0])
    out = vectors.aggregate(x[:, None, :], which=["mean", "pca"])
    pc, mean = out["pca"][0], out["mean"][0]
    assert abs(pc[0]) > 0.99 * pc.norm()                        # points along x
    assert torch.dot(pc, mean) > 0                               # same sign as the mean
    assert pc.norm() == pytest.approx(mean.norm().item(), rel=1e-5)
