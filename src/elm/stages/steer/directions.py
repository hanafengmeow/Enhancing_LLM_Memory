"""The direction and absolute strength of every setting: real and shuffled vectors read from the vectors
runs by kind, method, aggregation and seed (never by file name); random directions drawn from the seed
(unit Gaussian per layer) at run time; alpha_abs = alpha x the typical hidden-state norm of the layer.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from ...common import runs
from ...llm.hooks import Steer
from ..vectors.results import REAL, SHUFFLED, load_vectors, natural_norms, typical_norms
from .settings import RANDOM, Setting


@lru_cache(maxsize=64)
def random_direction(seed: int, n_layers: int, d: int) -> torch.Tensor:
    """``[n_layers, d]`` Gaussian directions at unit length per layer; the same for the same seed."""
    g = torch.Generator().manual_seed(int(seed))
    r = torch.randn(n_layers, d, generator=g)
    return r / r.norm(dim=-1, keepdim=True)


class Directions:
    """Every stored vector of the vectors runs, keyed by (kind, method, aggregation, seed), plus the typical
    norm per layer and the natural relative norm of the reference vector (the anchor of the alpha grid)."""

    def __init__(self, vectors: dict[tuple, torch.Tensor], typical: dict[int, float],
                 relative_norm: dict[int, float] | None, runs_used: dict[str, str]):
        self.vectors = vectors
        self.typical = typical
        self.relative_norm = relative_norm
        self.runs_used = runs_used                     # method -> run reference
        some = next(iter(vectors.values()))
        self.n_layers, self.d = int(some.shape[0]), int(some.shape[1])

    @property
    def methods(self) -> list[str]:
        return sorted(self.runs_used)

    def full_vector(self, s: Setting) -> torch.Tensor:
        """``[n_layers, d]`` of the setting's direction, before the sign and the layer are applied."""
        if s.kind == RANDOM:
            return random_direction(s.seed, self.n_layers, self.d)
        key = (s.kind, s.method, s.aggregation, s.seed)
        if key not in self.vectors:
            raise KeyError(f"no stored vector for {s.setting_id}: kind {s.kind}, method {s.method}, "
                           f"aggregation {s.aggregation}, seed {s.seed} (runs: {self.runs_used})")
        return self.vectors[key]

    def vector(self, s: Setting) -> torch.Tensor:
        """``[d]``: the unit direction at the setting's layer, times its sign."""
        return float(s.sign) * self.full_vector(s)[s.layer]

    def alpha_abs(self, s: Setting) -> float:
        return float(s.alpha) * float(self.typical[s.layer])

    def steer(self, settings: list[Setting], repeats: int = 1) -> Steer:
        """One push for a batch of ``settings`` that share a layer and a position: row r of the batch carries
        setting ``settings[r // repeats]`` (``repeats`` rows per setting, e.g. one per candidate)."""
        layers, positions = {s.layer for s in settings}, {s.position for s in settings}
        if len(layers) != 1 or len(positions) != 1:
            raise ValueError(f"one push needs one layer and one position, got layers {layers}, positions {positions}")
        vectors = torch.stack([self.vector(s) for s in settings for _ in range(repeats)])
        alphas = torch.tensor([self.alpha_abs(s) for s in settings for _ in range(repeats)])
        return Steer(layers.pop(), vectors, alphas, positions.pop())


def load_directions(vectors_runs: list[str], model: str | None, smoke: bool, reference: dict | None = None) -> Directions:
    """The vectors of every run in ``vectors_runs`` (checked: exist, complete, same model), the typical norm
    of the reference method's run (``reference`` = {method, aggregation}, default c1 mean) and the
    relative norm natural / typical of the reference vector per layer (None when that run is absent)."""
    if not vectors_runs:
        raise runs.UpstreamError("name at least one vectors run (vectors_runs: in the experiment, or --vectors-runs)")
    ref = {"method": "c1", "aggregation": "mean", **(reference or {})}
    vectors: dict[tuple, torch.Tensor] = {}
    dirs: dict[str, Path] = {}
    for run in vectors_runs:
        run_dir = runs.check_upstream(run, model, smoke)
        for v in load_vectors(run_dir):
            if v["kind"] not in (REAL, SHUFFLED):
                continue
            if v["method"] in dirs and dirs[v["method"]] != run_dir:
                raise runs.UpstreamError(f"two vectors runs hold method {v['method']!r}: {dirs[v['method']]} and {run_dir}")
            dirs[v["method"]] = run_dir
            vectors[(v["kind"], v["method"], v["aggregation"], int(v["seed"]))] = v["vector"]
    if not vectors:
        raise runs.UpstreamError(f"no vectors_*.pt in {vectors_runs}")
    typical_run = dirs.get(ref["method"]) or next(iter(dirs.values()))
    typical = typical_norms(typical_run)
    relative = None
    if ref["method"] in dirs:
        nat = natural_norms(dirs[ref["method"]], ref["aggregation"])
        relative = {L: nat[L] / typical[L] for L in nat}
    return Directions(vectors, typical, relative, {m: runs.run_ref(d) for m, d in dirs.items()})
