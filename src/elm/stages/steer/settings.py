"""One steering setting is data, not code (plan_v3_code.md section 4): a frozen record with a stable id, the
grid of a run expanded from its experiment file, and the direction and absolute strength of every setting.

A setting = (kind, method, aggregation, seed, layer, alpha, position, sign). ``alpha`` is a fraction of
the typical hidden-state norm of the layer (the push is alpha x typical norm x the unit vector); the
alphas of a layer are, unless the file lists them, multiples of the natural relative norm of the C1 mean
vector at that layer (natural norm / typical norm), so alpha = 1 x r_L is "the push the data suggests".
Controls share the cell (layer, alpha, position) of the real settings: ``random`` directions (drawn
from the seed at run time) and ``shuffled`` vectors (read from the vectors runs by kind). ``sign`` -1
is -v, the sign control of the same +v setting (``is_eligible`` is False: reported, never kept). The
baseline (no push) has the id results.BASELINE.

``Directions`` (the second half): every stored vector of the vectors runs, keyed by (kind, method,
aggregation, seed), never by file name; random directions drawn from the seed (unit Gaussian per layer) at
run time; alpha_abs = alpha x the typical hidden-state norm of the layer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch

from ...common import runs, upstream
from ...llm.hooks import DEFAULT_MODE, Steer, mode_name
from ..vectors.results import REAL, SHUFFLED, load_vectors, natural_norms, typical_norms
from .results import BASELINE, MINUS, PLUS, SETTING_KEYS, SIGNS, alpha_label, cell_name  # noqa: F401  (alpha_label: kept importable from here)

RANDOM = "random"
KINDS = (REAL, RANDOM, SHUFFLED)
CONTROL_KINDS = (RANDOM, SHUFFLED)
NONE = "none"                      # method / aggregation of a random direction
SIGN_WORD = {PLUS: "plus", MINUS: "minus"}   # POSITION_SHORT (results.py) names the position in ids and shard files
ALPHAS_FROM_NORM = "multiples"     # grid.alphas: this word, or a list of explicit alphas


@dataclass(frozen=True)
class Setting:
    kind: str          # real | random | shuffled
    method: str        # c1 | c2 | none
    aggregation: str   # mean | wmean | median | pca | none
    seed: int          # 0 for real vectors; the draw of a random direction or the flip seed of a shuffled vector
    layer: int
    alpha: float       # fraction of the typical hidden-state norm
    position: str      # a mode of llm/hooks.py
    sign: int          # +1 | -1

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.sign not in SIGNS:
            raise ValueError(f"sign must be +1 or -1, got {self.sign!r}")
        object.__setattr__(self, "position", mode_name(self.position))
        object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "layer", int(self.layer))
        object.__setattr__(self, "seed", int(self.seed))

    @property
    def setting_id(self) -> str:
        """``real-c1-mean-L28-a0.08-p1gen-plus``, ``random-s7-L28-a0.08-p1gen-plus``, ``shuffled-c1-s3-L28-...``."""
        tail = f"{self.cell_name}-{SIGN_WORD[self.sign]}"
        if self.kind == REAL:
            return f"{REAL}-{self.method}-{self.aggregation}-{tail}"
        if self.kind == RANDOM:
            return f"{RANDOM}-s{self.seed}-{tail}"
        return f"{SHUFFLED}-{self.method}-s{self.seed}-{tail}"

    @property
    def cell(self) -> tuple[int, float, str]:
        return (self.layer, self.alpha, self.position)

    @property
    def cell_name(self) -> str:
        """The cell as a short name, ``L28-a0.08-p1gen`` (results.cell_name)."""
        return cell_name(self.layer, self.alpha, self.position)

    @property
    def is_control(self) -> bool:
        """A random direction or a label-shuffled vector (a null of its cell)."""
        return self.kind in CONTROL_KINDS

    @property
    def is_eligible(self) -> bool:
        """A real vector pushed as +v: the only settings a keep rule may keep. -v (sign -1) is the sign
        control of its +v setting: reported next to it, never kept, never counted as real."""
        return self.kind == REAL and self.sign == PLUS

    def to_dict(self) -> dict:
        return {"setting_id": self.setting_id, "kind": self.kind, "method": self.method, "aggregation": self.aggregation,
                "seed": self.seed, "layer": self.layer, "alpha": self.alpha, "position": self.position, "sign": self.sign}

    @classmethod
    def from_dict(cls, d: dict) -> "Setting":
        return cls(**{k: d[k] for k in SETTING_KEYS if k != "setting_id"})


def baseline_dict() -> dict:
    """The baseline's grid.json entry: the same keys, no vector."""
    return {"setting_id": BASELINE, "kind": BASELINE, "method": NONE, "aggregation": NONE, "seed": 0, "layer": -1,
            "alpha": 0.0, "position": NONE, "sign": 0}


# ── layers and alphas ────────────────────────────────────────────────────────

def parse_layers(spec, n_layers: int) -> list[int]:
    """``"every_4th"`` -> 0, 4, 8, ...; ``"all"`` -> every layer; a list or a string of numbers -> itself."""
    if isinstance(spec, int):
        spec = [spec]
    if isinstance(spec, str):
        if spec == "all":
            return list(range(n_layers))
        if spec.startswith("every_"):
            k = int(spec[len("every_"):].rstrip("thndsr"))
            return list(range(0, n_layers, k))
        spec = spec.replace(",", " ").split()
    layers = [int(x) for x in spec]
    bad = [L for L in layers if not 0 <= L < n_layers]
    if bad:
        raise ValueError(f"layers {bad} do not exist (the model has {n_layers})")
    return layers


def layer_alphas(layers: list[int], alphas, multiples, relative_norm: dict[int, float] | None) -> dict[int, list[float]]:
    """``{layer: alphas}``: explicit alphas for every layer, or the multiples of the layer's relative norm."""
    if alphas not in (None, ALPHAS_FROM_NORM):
        return {L: [float(a) for a in alphas] for L in layers}
    if relative_norm is None:
        raise ValueError("alphas as multiples need the natural relative norm per layer (from the vectors runs)")
    return {L: [float(m) * float(relative_norm[L]) for m in multiples] for L in layers}


# ── the grid ─────────────────────────────────────────────────────────────────

def expand_grid(grid: dict, n_layers: int, relative_norm: dict[int, float] | None = None,
                base: list[Setting] | None = None, defaults: dict | None = None) -> list[Setting]:
    """The settings of a run from its ``grid`` (the experiment file's section; ``defaults`` = base.yaml ->
    steer): real vectors x layers x alphas x positions x signs, then the controls of every cell. With
    ``base`` (the settings of the run this one continues: those it kept, or with ``grid.top_cells`` every
    eligible setting of its best cells, pipeline.base_settings), the real settings are those settings
    (optionally only the ids in ``grid.settings``), each at its OWN layer, alpha, position and sign (a
    setting kept at position ``all`` is re-run at ``all``); only when this grid names ``positions`` (or
    ``signs``) explicitly is the cross product with them run instead (screen B: every other position
    than the first applies only to the first ``positions_for_top`` settings; -v for every real vector)."""
    d = defaults or {}
    positions = [mode_name(p) for p in (grid.get("positions") or [d.get("position", DEFAULT_MODE)])]
    signs = [int(s) for s in (grid.get("signs") or [PLUS])]
    real: list[Setting] = []
    if base is not None:
        wanted = grid.get("settings")
        chosen = [s for s in base if wanted is None or s.setting_id in wanted]
        top = grid.get("positions_for_top")
        own_position, own_sign = not grid.get("positions"), not grid.get("signs")
        for i, s in enumerate(chosen):
            at = [s.position] if own_position else (positions if top is None or i < int(top) else positions[:1])
            for p in at:
                for sg in ([s.sign] if own_sign else signs):
                    real.append(replace(s, position=p, sign=sg))
    else:
        layers = parse_layers(grid.get("layers", "all"), n_layers)
        alphas = layer_alphas(layers, grid.get("alphas"), grid.get("alpha_multiples") or d.get("alpha_multiples", [1]), relative_norm)
        for method in grid.get("methods", []):
            for agg in grid.get("aggregations", []):
                for L in layers:
                    for a in alphas[L]:
                        for p in positions:
                            for sg in signs:
                                real.append(Setting(REAL, method, agg, 0, L, a, p, sg))
    cells = sorted({s.cell for s in real}, key=lambda c: (c[0], c[1], c[2]))
    methods = sorted({s.method for s in real})
    n_random = int(grid.get("n_random_controls", d.get("n_random_controls", 0)))
    n_shuffled = int(grid.get("n_shuffled_controls", d.get("n_shuffled_controls", 0)))
    controls: list[Setting] = []
    for L, a, p in cells:
        controls += [Setting(RANDOM, NONE, NONE, k, L, a, p, PLUS) for k in range(1, n_random + 1)]
        controls += [Setting(SHUFFLED, m, "mean", k, L, a, p, PLUS) for m in methods for k in range(1, n_shuffled + 1)]
    seen, out = set(), []
    for s in real + controls:
        if s.setting_id not in seen:
            seen.add(s.setting_id)
            out.append(s)
    return out


# ── the directions and strengths ─────────────────────────────────────────────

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
        run_dir = upstream.check_upstream(run, model, smoke)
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
