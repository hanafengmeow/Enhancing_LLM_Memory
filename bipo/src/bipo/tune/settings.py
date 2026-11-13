"""The settings a tune run answers: the unpushed baseline, the trained vector of each compared epoch at each strength,
and at each strength the random control directions of the same length (user, 2026-11-12).

Every pushed setting adds ``alpha_abs * unit direction`` at every position of the layer's output. The length is the same
for every setting of one strength: ``multiplier * |v of the reference epoch|`` (the reference epoch: the last), so the
epochs differ only in direction and share one set of controls (one control set per strength, not per epoch). The random
directions are shared_core.stats.directions.random_direction(seed, n_layers, d) at the layer: the same seed and layer give
the direction CAA's tune and test runs used.

Example (epochs [best -> 7, 10, 20], strengths [0.5, 1, 2], 4 random seeds): 1 baseline + 3 x 3 vectors + 3 x 4
controls = 22 settings; with |v_20| = 3.0 the strength 2 pushes have length 6.0, bipo-ep7-m2 among them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from shared_core.stats.directions import random_direction

BASELINE, BIPO, RANDOM = "baseline", "bipo", "random"
BEST = "best"                     # in the experiment file's epochs: the train run's best_epoch (lowest eval loss)


@dataclass(frozen=True)
class Setting:
    kind: str
    epoch: int | None = None
    multiplier: float | None = None
    seed: int | None = None

    @property
    def id(self) -> str:
        """``baseline``, ``bipo-ep10-m2``, ``random-s3-m0.5``."""
        if self.kind == BASELINE:
            return BASELINE
        m = f"m{self.multiplier:g}"
        return f"{BIPO}-ep{self.epoch}-{m}" if self.kind == BIPO else f"{RANDOM}-s{self.seed}-{m}"


def resolve_epochs(asked: list, best_epoch: int, n_epochs: int) -> list[int]:
    """The epochs to compare: ``best`` becomes the train run's best epoch; repeats dropped, order kept; an epoch the run
    did not save is refused."""
    out = []
    for e in asked:
        e = best_epoch if e == BEST else e
        if not isinstance(e, int) or not 1 <= e <= n_epochs:
            raise ValueError(f"epoch {e!r} is not one the train run saved (1..{n_epochs}, or {BEST!r})")
        if e not in out:
            out.append(e)
    return out


def plan(epochs: list[int], multipliers: list[float], n_random: int) -> list[Setting]:
    """Baseline first, then per strength the vectors of every epoch and the random seeds 1..n_random."""
    out = [Setting(BASELINE)]
    for m in multipliers:
        out += [Setting(BIPO, epoch=e, multiplier=m) for e in epochs]
        out += [Setting(RANDOM, multiplier=m, seed=s) for s in range(1, n_random + 1)]
    return out


def push(setting: Setting, vectors: dict[int, torch.Tensor], reference_norm: float, layer: int,
         n_layers: int) -> tuple[torch.Tensor, float] | None:
    """``(unit direction [d], alpha_abs)`` of a pushed setting, None for the baseline (module docstring)."""
    if setting.kind == BASELINE:
        return None
    d = next(iter(vectors.values())).shape[0]
    if setting.kind == BIPO:
        v = vectors[setting.epoch].float()
        direction = v / v.norm()
    else:
        direction = random_direction(setting.seed, n_layers, d)[layer]
    return direction, float(setting.multiplier * reference_norm)
