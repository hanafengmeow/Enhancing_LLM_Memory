"""The steering hook: add a push (``alpha_abs * vector``) to the output of one decoder layer, per row, at
every token from a start position on. The four position modes are defined here and nowhere else.

Positions are content positions: the index of a token among the real tokens of its row, which is the
``position_ids`` every decoder layer receives (``generate`` derives them from the attention mask, so left
padding does not shift them; llm/batching.py does the same for our own forward passes). The push is
added where ``position_ids >= start``, so a prefill, a decode step, a teacher-forced pass and a cached
suffix pass (llm/scoring.py) all steer exactly the same tokens. A layer call without ``position_ids``
(another transformers version) raises instead of guessing them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Where the push goes. start = the first content position that is pushed.
#   p1_and_generated  the last prompt token (P1, the "\n\n" after </think>) and every generated token
#   assistant_turn    every token from the <|im_start|> of the assistant turn on
#   generated_only    generated tokens only (the first token is predicted from an unpushed prompt)
#   all               every token, the question included
POSITION_MODES = ("p1_and_generated", "assistant_turn", "generated_only", "all")
DEFAULT_MODE = "p1_and_generated"
LEGACY_MODES = {"generated": "generated_only"}     # the name the steer stage used before plan v3


def mode_name(mode: str) -> str:
    """A position mode checked (the old name "generated" is accepted and mapped)."""
    mode = LEGACY_MODES.get(mode, mode)
    if mode not in POSITION_MODES:
        raise ValueError(f"positions must be one of {POSITION_MODES}, got {mode!r}")
    return mode


def start_positions(mode: str, prompt_len=None, assistant_start=None) -> torch.Tensor:
    """The first content position the push is added to: a 0-d long tensor, or ``[B]`` when ``prompt_len``
    / ``assistant_start`` are given per row. ``prompt_len`` = real prompt tokens of each row (pads not
    counted); ``assistant_start`` = the index of the assistant turn's ``<|im_start|>`` (assistant_turn only).
    """
    mode = mode_name(mode)
    if mode == "all":
        return torch.tensor(0, dtype=torch.long)
    if mode == "assistant_turn":
        if assistant_start is None:
            raise ValueError("assistant_turn needs assistant_start (the index of the assistant's <|im_start|>)")
        start = torch.as_tensor(assistant_start, dtype=torch.long)
        if (start < 0).any():
            raise ValueError("assistant_turn: a row has no assistant turn (<|im_start|> not found)")
        return start
    if prompt_len is None:
        raise ValueError(f"{mode} needs prompt_len (the number of prompt tokens per row)")
    n = torch.as_tensor(prompt_len, dtype=torch.long)
    return n - 1 if mode == "p1_and_generated" else n


@dataclass(frozen=True)
class Steer:
    """One push for a batch: the layer, the vectors (``[d]`` for every row or ``[B, d]`` one per row), the
    absolute strength (alpha x typical norm; a number or ``[B]``) and the position mode."""

    layer: int
    vectors: torch.Tensor
    alpha_abs: float | torch.Tensor = 1.0
    mode: str = DEFAULT_MODE

    def __post_init__(self):
        object.__setattr__(self, "mode", mode_name(self.mode))
        a = self.alpha_abs
        if not isinstance(a, (int, float)):
            object.__setattr__(self, "alpha_abs", torch.as_tensor(a, dtype=torch.float32).reshape(-1))

    def rows(self, a: int, b: int) -> "Steer":
        """The push of rows ``a:b`` of the batch (for a batch run in several parts)."""
        v = self.vectors if self.vectors.dim() == 1 else self.vectors[a:b]
        al = self.alpha_abs if isinstance(self.alpha_abs, (int, float)) else self.alpha_abs[a:b]
        return Steer(self.layer, v, al, self.mode)

    def hook(self, model, prompt_len=None, assistant_start=None) -> "SteeringHook":
        """Register the hook for a batch whose rows have ``prompt_len`` prompt tokens (and the assistant
        turn at ``assistant_start``); use it as a context manager."""
        return SteeringHook(model, self.layer, self.vectors, self.alpha_abs, self.mode, prompt_len, assistant_start)


class SteeringHook:
    """Add ``alpha_abs[i] * vectors[i]`` to row i of the output of ``model.model.layers[layer]`` at every
    token whose content position is >= the start of ``mode`` (see ``start_positions``).

    ``prompt_len`` (int or per row) fixes the start. Without it (the pre-v3 callers, which pass
    ``positions=`` and ``alpha=``), the start is inferred from each pass that begins a sequence (a pass
    that contains position 0: a prefill or a teacher-forced pass) and kept for the decode steps that
    follow; a cached or continued pass then needs ``prompt_len``. Call ``.remove()`` when done, or use
    it as a context manager.
    """

    def __init__(self, model, layer: int, vectors: torch.Tensor, alpha_abs=1.0, mode: str = DEFAULT_MODE,
                 prompt_len=None, assistant_start=None, *, positions: str | None = None, alpha=None):
        if positions is not None:          # the old keyword for mode
            mode = positions
        if alpha is not None:              # the old keyword for alpha_abs (always the absolute multiplier)
            alpha_abs = alpha
        self.mode = mode_name(mode)
        v = torch.as_tensor(vectors).detach().float()
        if v.dim() == 1:
            v = v[None]
        if v.dim() != 2:
            raise ValueError(f"vectors must be [d] or [B, d], got shape {tuple(v.shape)}")
        a = torch.as_tensor(alpha_abs, dtype=torch.float32).reshape(-1)
        if a.numel() not in (1, v.shape[0]) and v.shape[0] != 1:
            raise ValueError(f"alpha_abs has {a.numel()} values for {v.shape[0]} vectors")
        self.push = a[:, None] * v                                   # [B or 1, d] float32
        fixed = self.mode == "all" or prompt_len is not None or assistant_start is not None
        self.start = start_positions(self.mode, prompt_len, assistant_start).reshape(-1) if fixed else None
        self._inferred: torch.Tensor | None = None
        self._push_on: dict[tuple, torch.Tensor] = {}
        self.handle = model.model.layers[layer].register_forward_hook(self._hook, with_kwargs=True)

    # ── the hook ──────────────────────────────────────────────────────────────

    def _hook(self, module, args, kwargs, output):
        hidden = output[0] if isinstance(output, tuple) else output     # [B, T, d]
        pos = self._content_positions(kwargs, hidden)                   # [B or 1, T]
        start = self._start_for(pos).to(pos.device).reshape(-1, 1)      # [B or 1, 1]
        push = self._push_for(hidden)                                   # [B or 1, 1, d]
        if push.shape[0] not in (1, hidden.shape[0]):
            raise ValueError(f"{push.shape[0]} vectors for a batch of {hidden.shape[0]} rows")
        steered = torch.where((pos >= start)[..., None], hidden + push, hidden)
        if isinstance(output, tuple):
            return (steered,) + tuple(output[1:])
        return steered

    @staticmethod
    def _content_positions(kwargs: dict, hidden: torch.Tensor) -> torch.Tensor:
        """The ``position_ids`` the decoder layer received (``[B or 1, T]``). Without them the hook cannot
        tell a padded row's content positions apart (an ``arange`` would push the pads and shift every
        left-padded row), so a transformers version that stops passing them to the layers is refused."""
        pos = kwargs.get("position_ids")
        if pos is None:
            import transformers
            raise RuntimeError(f"the decoder layer received no position_ids (transformers {transformers.__version__}, "
                               f"layer kwargs {sorted(kwargs)}): the steering hook needs them to find each row's content "
                               "positions; pin a transformers version whose decoder layers take position_ids")
        return pos.to(hidden.device)

    def _start_for(self, pos: torch.Tensor) -> torch.Tensor:
        if self.start is not None:
            return self.start
        if bool((pos.min(dim=1).values == 0).all()):       # a pass that begins the sequence(s)
            self._inferred = start_positions(self.mode, prompt_len=pos.max(dim=1).values + 1).reshape(-1)
        elif self._inferred is None:
            raise ValueError("the first pass under this hook must begin a sequence; give prompt_len for a "
                             "cached or continued pass")
        return self._inferred

    def _push_for(self, hidden: torch.Tensor) -> torch.Tensor:
        key = (hidden.device, hidden.dtype)
        if key not in self._push_on:
            self._push_on[key] = self.push.to(device=hidden.device, dtype=hidden.dtype)[:, None, :]
        return self._push_on[key]

    # ── lifetime ──────────────────────────────────────────────────────────────

    def remove(self) -> None:
        self.handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False
