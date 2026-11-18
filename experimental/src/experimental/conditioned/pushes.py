"""The two trained pushes of the study, both float32 and both capped at the same length:

    constant  one vector v, the same for every question (the comparator: BiPO's objective at this study's site)
    map       v(s) = W2 gelu(W1 layernorm(s)), s the question's state (5120 -> hidden -> 5120); W2 starts at zero, so the
              push starts at zero and the first loss is log 2, as BiPO's zero start

The cap: a push longer than ``cap`` is scaled down to length ``cap`` (differentiable; a push of length 0 stays 0).
"""

from __future__ import annotations

import torch

KINDS = ("constant", "map")


def capped(v: torch.Tensor, cap: float) -> torch.Tensor:
    """Each row of ``v`` scaled to length ``cap`` when longer; unchanged otherwise."""
    n = v.norm(dim=-1, keepdim=True)
    return v * torch.clamp(cap / n.clamp_min(1e-12), max=1.0)


class ConstantPush(torch.nn.Module):
    def __init__(self, d: int, cap: float):
        super().__init__()
        self.vec, self.cap = torch.nn.Parameter(torch.zeros(d)), float(cap)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return capped(self.vec.expand(states.shape[0], -1), self.cap)


class MapPush(torch.nn.Module):
    def __init__(self, d: int, hidden: int, cap: float):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d)
        self.down = torch.nn.Linear(d, hidden)
        self.up = torch.nn.Linear(hidden, d)
        torch.nn.init.zeros_(self.up.weight)
        torch.nn.init.zeros_(self.up.bias)
        self.cap = float(cap)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return capped(self.up(torch.nn.functional.gelu(self.down(self.norm(states.float())))), self.cap)


def make_push(kind: str, d: int, hidden: int, cap: float) -> torch.nn.Module:
    if kind not in KINDS:
        raise ValueError(f"push must be one of {KINDS}, got {kind!r}")
    return ConstantPush(d, cap) if kind == "constant" else MapPush(d, hidden, cap)
