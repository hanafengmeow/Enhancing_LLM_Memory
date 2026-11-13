"""The trainable steering vector: one float32 parameter of the model's hidden size, added (times the sign d) to the output
of one decoder layer at EVERY position, prompt, answer and pads alike, as the authors' code does (train.py:40-54, the
block wrapper `output[0] + multiplier * vec`, no position mask; the paper's footnote to Eq. 2: "add v to every token's
activation"; user, 2026-11-12: "我们也所有位置吧"). The model's weights stay frozen; only the vector gets a gradient.

Sign 0 switches the push off without touching the parameter: the reference log p of a step is computed in the same
batch under sign 0, so at v = 0 the policy and the reference are the same numbers and the loss is exactly log 2.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

SIGNS = (-1, 0, 1)


class SteeringVector(torch.nn.Module):
    """``vec`` (zeros at the start, as Algorithm 1 line 1 and train.py:49) and the current ``sign``."""

    def __init__(self, hidden_size: int, init: torch.Tensor | None = None):
        super().__init__()
        start = torch.zeros(hidden_size, dtype=torch.float32) if init is None else init.detach().float().clone()
        if start.shape != (hidden_size,):
            raise ValueError(f"the vector must have shape ({hidden_size},), got {tuple(start.shape)}")
        self.vec = torch.nn.Parameter(start)
        self.sign = 0
        self.masks = None             # {name: [rows, T] bool}, set around a forward to measure the hidden states there
        self.norms = {}               # {name: [1-D tensors]}: the measured lengths, pooled until median_norms()

    def set_sign(self, sign: int) -> None:
        if sign not in SIGNS:
            raise ValueError(f"sign must be one of {SIGNS}, got {sign!r}")
        self.sign = sign

    def push(self, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden + sign * vec`` at every position (vec cast to the hidden states' dtype; the cast keeps the gradient).
        With ``masks`` set, first collects the lengths of the unpushed states at each mask's positions (``norms``)."""
        if self.masks is not None:
            lengths = hidden.detach().float().norm(dim=-1)
            for name, mask in self.masks.items():
                self.norms.setdefault(name, []).append(lengths[mask.to(hidden.device)].cpu())
        if self.sign == 0:
            return hidden
        return hidden + self.sign * self.vec.to(dtype=hidden.dtype, device=hidden.device)

    def median_norms(self) -> dict[str, float]:
        """The median of the lengths collected since the last call, per mask name, pooled over every measured forward;
        the collection is emptied."""
        out = {name: float(torch.cat(parts).median()) for name, parts in self.norms.items()}
        self.norms = {}
        return out


def freeze(model) -> None:
    """No weight of the model takes a gradient (only the vector is trained: train.py:184-186)."""
    for p in model.parameters():
        p.requires_grad_(False)


@contextmanager
def attached(model, layer: int, vector: SteeringVector):
    """Add ``vector`` to the output of ``model.model.layers[layer]`` (the residual stream after that decoder layer, the
    layer the authors wrap) while the context is open."""
    layers = model.model.layers
    if not 0 <= layer < len(layers):
        raise ValueError(f"layer {layer} is not a decoder layer of this model (0..{len(layers) - 1})")

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        pushed = vector.push(hidden)
        return (pushed,) + tuple(output[1:]) if isinstance(output, tuple) else pushed

    handle = layers[layer].register_forward_hook(hook)
    try:
        yield vector
    finally:
        handle.remove()
