"""One steering setting is data, not code (plan_v3_code.md section 4): a frozen record with a stable id, the
grid of a run (the experiment file's ``grid`` with the command-line flags on top, its defaults in base.yaml ->
steer, every key checked) expanded into settings, and the direction and absolute strength of every setting.

A setting = (kind, method, aggregation, seed, layer, alpha, position, sign). ``alpha`` is a fraction of the
layer's typical hidden-state norm; unless the grid lists them, a layer's alphas are multiples of the natural
relative norm of the C1 mean vector there, so alpha = 1 x r_L is "the push the data suggests". Controls share
the cell (layer, alpha, position) of the real settings: ``random`` directions (drawn from the seed at run time)
and ``shuffled`` vectors of the cell's own methods only (plan v3 section 1.6; results.own_controls). ``sign``
-1 is -v, the sign control of its +v setting (``is_eligible`` False: reported, never kept).

``Directions``: every stored vector of the vectors runs by (kind, method, aggregation, seed), never by file name;
random directions from the seed (unit Gaussian per layer); alpha_abs = alpha x the layer's typical norm."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch

from ...common import runs, upstream
from ...common.config import ConfigError, check_keys, load_config
from ...llm.hooks import Steer, mode_name
from ..vectors.results import REAL, SHUFFLED, SHUFFLED_AGGREGATION, load_vectors, natural_norms, typical_norms
from .results import BASELINE, CONTROL_KINDS, KINDS, MINUS, PLUS, RANDOM, SETTING_KEYS, SIGNS, cell_name

NONE = "none"                      # method / aggregation of a random direction
SIGN_WORD = {PLUS: "plus", MINUS: "minus"}   # POSITION_SHORT (results.py) names the position in ids and shard files
ALPHAS_FROM_NORM = "multiples"     # grid.alphas: this word, or a list of explicit alphas
# The keys of an experiment's grid (common/config.check_keys refuses any other: a misspelt n_shuffled_control would
# have run screen B without shuffled controls; audit CFG-C1); grid.keep has keep.KEEP_KEYS.
GRID_KEYS = ("mode", "methods", "aggregations", "layers", "alphas", "alpha_multiples", "positions", "positions_for_top", "signs",
             "settings", "top_cells", "n_random_controls", "n_shuffled_controls", "batch_size", "rerun_cut_off", "keep", "order", "first_layers")
# base.yaml -> steer: the defaults of the grid and the stage's own settings (no second default in code).
STEER_KEYS = ("mode", "position", "alphas", "alpha_multiples", "alpha_reference", "signs", "n_random_controls",
              "n_shuffled_controls", "batch_size", "max_new_tokens_first_name", "rerun_cut_off", "keep", "order", "first_layers")
REFERENCE_KEYS = ("method", "aggregation")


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


# ── the grid of a run ────────────────────────────────────────────────────────

def steer_defaults() -> dict:
    """base.yaml -> steer, checked (STEER_KEYS, and the reference vector's keys)."""
    d = check_keys(load_config()["steer"], STEER_KEYS, "config/base.yaml steer")
    check_keys(d["alpha_reference"], REFERENCE_KEYS, "config/base.yaml steer.alpha_reference")
    return d


def merge_grid(grid: dict | None, layers=None, alphas=None, positions=None) -> dict:
    """The run's grid: the experiment's ``grid`` (checked: GRID_KEYS) with the command-line flags on top (a flag
    given replaces the key: ``layers`` as typed, e.g. ``["every_4th"]`` or ``["0", "4"]``)."""
    out = dict(check_keys(grid, GRID_KEYS, "grid of the steer experiment"))
    for key, value in (("layers", layers), ("alphas", alphas), ("positions", positions)):
        if value is not None:
            out[key] = value
    return out


def parse_layers(spec, n_layers: int) -> list[int]:
    """``"every_4th"`` -> 0, 4, 8, ...; ``"all"`` -> every layer; a list or a string of numbers -> itself
    (a list holding one word, as the command line gives it, is that word)."""
    if isinstance(spec, (list, tuple)) and len(spec) == 1 and isinstance(spec[0], str) and not spec[0].strip().isdigit():
        spec = spec[0]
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
        raise ConfigError(f"layers {bad} do not exist (the model has {n_layers})")
    return layers


def layer_alphas(layers: list[int], alphas, multiples, relative_norm: dict[int, float] | None) -> dict[int, list[float]]:
    """``{layer: alphas}``: explicit alphas for every layer, or the multiples of the layer's relative norm."""
    if alphas != ALPHAS_FROM_NORM:
        return {L: [float(a) for a in alphas] for L in layers}
    if relative_norm is None:
        raise ConfigError("alphas as multiples need the natural relative norm per layer (the reference vector's vectors run)")
    return {L: [float(m) * float(relative_norm[L]) for m in multiples] for L in layers}


def expand_grid(grid: dict, n_layers: int, relative_norm: dict[int, float] | None = None,
                base: list[Setting] | None = None, defaults: dict | None = None) -> list[Setting]:
    """The settings of a run from its ``grid`` (``defaults`` = base.yaml -> steer, read with no fallback):
    real vectors x layers x alphas x positions x signs, then the controls of every cell. With ``base`` (the
    settings of the run this one continues: those it kept, or with ``grid.top_cells`` every eligible setting of
    its best cells, pipeline.base_settings), the settings are those (only the ids of ``grid.settings`` when it
    names some; an id it does not hold is refused), each at its OWN layer, alpha, position and sign (a setting
    kept at position ``all`` is re-run at ``all``); only when this grid names ``positions`` (or ``signs``)
    explicitly is the cross product with them run instead (screen B: every other position than the first
    applies only to the first ``positions_for_top`` settings; -v for every real vector). A fresh grid names its
    methods, aggregations and layers; with ``grid.settings`` (the test run) it is expanded, then cut to the real +v
    settings named (an id it does not expand to is refused) and their cells' controls: ``n_random_controls``
    random directions and ``n_shuffled_controls`` shuffled vectors per method of the cell's real settings."""
    d = defaults if defaults is not None else steer_defaults()
    real: list[Setting] = []
    if base is not None:
        wanted, known = grid.get("settings"), {s.setting_id for s in base}
        unknown = [w for w in (wanted or []) if w not in known]
        if unknown:
            raise ConfigError(f"grid.settings names {unknown}, which the run continued does not hold (it holds {sorted(known)})")
        chosen = [s for s in base if wanted is None or s.setting_id in wanted]
        top, positions = grid.get("positions_for_top"), [mode_name(p) for p in grid.get("positions") or []]
        for i, s in enumerate(chosen):
            at = [s.position] if not positions else (positions if top is None or i < int(top) else positions[:1])
            for p in at:
                for sg in [s.sign] if not grid.get("signs") else [int(x) for x in grid["signs"]]:
                    real.append(replace(s, position=p, sign=sg))
    else:
        missing = [k for k in ("methods", "aggregations", "layers") if k not in grid]
        if missing:
            raise ConfigError(f"a grid that continues no run names its {', '.join(missing)} (no default: they choose what is pushed)")
        layers = parse_layers(grid["layers"], n_layers)
        alphas = layer_alphas(layers, grid.get("alphas", d["alphas"]), grid.get("alpha_multiples", d["alpha_multiples"]), relative_norm)
        positions = [mode_name(p) for p in grid.get("positions") or [d["position"]]]
        signs = [int(s) for s in grid.get("signs") or d["signs"]]
        real = [Setting(REAL, method, agg, 0, L, a, p, sg) for method in grid["methods"] for agg in grid["aggregations"]
                for L in layers for a in alphas[L] for p in positions for sg in signs]
        wanted = grid.get("settings")
        if unknown := [w for w in wanted or [] if w not in {s.setting_id for s in real if s.is_eligible}]:
            raise ConfigError(f"grid.settings names {unknown}, which this grid does not expand to as real +v settings")
        real = [s for s in real if wanted is None or s.setting_id in wanted]
    cells: dict[tuple, set[str]] = {}
    for s in real:
        cells.setdefault(s.cell, set()).update([s.method] if s.kind == REAL else [])
    n_random, n_shuffled = (int(grid.get(k, d[k])) for k in ("n_random_controls", "n_shuffled_controls"))
    controls: list[Setting] = []
    for (L, a, p), methods in sorted(cells.items()):
        controls += [Setting(RANDOM, NONE, NONE, k, L, a, p, PLUS) for k in range(1, n_random + 1)]
        controls += [Setting(SHUFFLED, m, SHUFFLED_AGGREGATION, k, L, a, p, PLUS) for m in sorted(methods) for k in range(1, n_shuffled + 1)]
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

    def missing(self, settings: list[Setting]) -> list[str]:
        """The ids of the settings whose stored vector the vectors runs do not hold (a random direction needs none):
        checked before the model is loaded, so e.g. ``n_shuffled_controls`` above a run's ``n_shuffled`` stops the
        run at once instead of in the middle."""
        return [s.setting_id for s in settings if s.kind != RANDOM and (s.kind, s.method, s.aggregation, s.seed) not in self.vectors]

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


def load_directions(vectors_runs: list[str], model: str | None, smoke: bool, reference: dict) -> Directions:
    """The vectors of every run in ``vectors_runs`` (checked: exist, complete, same model), the typical norm
    of the reference method's run (``reference`` = base.yaml steer.alpha_reference: {method, aggregation}) and
    the relative norm natural / typical of the reference vector per layer (None when that run is absent)."""
    if not vectors_runs:
        raise runs.UpstreamError("name at least one vectors run (vectors_runs: in the experiment, or --vectors-runs)")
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
    typical_run = dirs.get(reference["method"]) or next(iter(dirs.values()))
    typical = typical_norms(typical_run)
    relative = None
    if reference["method"] in dirs:
        nat = natural_norms(dirs[reference["method"]], reference["aggregation"])
        relative = {L: nat[L] / typical[L] for L in nat}
    return Directions(vectors, typical, relative, {m: runs.run_ref(d) for m, d in dirs.items()})
