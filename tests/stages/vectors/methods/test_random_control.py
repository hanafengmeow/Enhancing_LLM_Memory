"""Random control vectors (elm.stages.vectors.methods.random_control)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors.methods.random_control import random_like  # noqa: E402


def test_random_like_keeps_the_norm_per_layer():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 8, generator=g)
    diffs = base[None] + 0.1 * torch.randn(20, 2, 8, generator=g)
    v = diffs.mean(0)
    r0, r1 = random_like(v, 0), random_like(v, 1)
    assert torch.allclose(r0.norm(dim=-1), v.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(r0, r1) and torch.allclose(r0, random_like(v, 0))
