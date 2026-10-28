"""The random control directions (copied from elm.stages.steer.settings.random_direction: the same seed
gives the same direction)."""

from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=64)
def random_direction(seed: int, n_layers: int, d: int) -> torch.Tensor:
    """``[n_layers, d]`` Gaussian directions at unit length per layer; the same for the same seed."""
    g = torch.Generator().manual_seed(int(seed))
    r = torch.randn(n_layers, d, generator=g)
    return r / r.norm(dim=-1, keepdim=True)

