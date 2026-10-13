"""The steering hook: add ``alpha * vector`` to the output of one decoder layer."""

from __future__ import annotations

import torch

POSITION_MODES = ("all", "generated", "p1_and_generated")


class SteeringHook:
    """Add ``alpha * vector`` to the output of one decoder layer.

    ``positions`` decides where the vector is added:
      * "all"               -- every position, during prefill and decoding
      * "generated"         -- only the tokens being generated (nothing during prefill)
      * "p1_and_generated"  -- the last prompt token (P1) during prefill, then every generated token

    During prefill the layer sees the whole prompt (sequence length > 1);
    during each decode step it sees exactly one token (sequence length == 1),
    where all three modes add the vector. Call ``.remove()`` when done, or use
    it as a context manager.
    """

    def __init__(self, model, layer: int, vector: torch.Tensor, alpha: float = 1.0,
                 positions: str = "generated", prompt_len: int | None = None):
        if positions not in POSITION_MODES:
            raise ValueError(f"positions must be one of {POSITION_MODES}, got {positions!r}")
        self.vector = vector.detach()
        self.alpha = float(alpha)
        self.positions = positions
        # Teacher forcing (prompt + answer in ONE forward pass): with prompt_len
        # set, "generated" adds the vector to every position >= prompt_len and
        # "p1_and_generated" from prompt_len - 1 on, so a replayed answer is
        # steered exactly like a generated one.
        self.prompt_len = prompt_len
        self.handle = model.model.layers[layer].register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        v = (self.alpha * self.vector).to(device=hidden.device, dtype=hidden.dtype)
        seq_len = hidden.shape[1]

        if seq_len > 1:  # prefill: the whole prompt at once
            if self.positions == "all":
                hidden = hidden + v
            elif self.prompt_len is not None and seq_len > self.prompt_len:
                start = self.prompt_len if self.positions == "generated" else self.prompt_len - 1
                hidden = hidden.clone()
                hidden[:, start:, :] = hidden[:, start:, :] + v
            elif self.positions == "p1_and_generated":
                hidden = hidden.clone()
                hidden[:, -1, :] = hidden[:, -1, :] + v
            # "generated": add nothing during prefill
        else:  # decode step: one generated token
            hidden = hidden + v

        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        return hidden

    def remove(self) -> None:
        self.handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False
