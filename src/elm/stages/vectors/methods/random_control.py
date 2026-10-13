"""Random control: Gaussian vectors with the same norm per layer as a given vector (3 seeds by
default). Answers "does ANY vector of this size help?"."""

from __future__ import annotations

import torch

NAME = "random"


def random_like(vector: torch.Tensor, seed: int) -> torch.Tensor:
    """A random vector with the same norm per layer as ``vector``."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(vector.shape, generator=g)
    return r / r.norm(dim=-1, keepdim=True) * vector.float().norm(dim=-1, keepdim=True)
