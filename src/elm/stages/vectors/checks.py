"""The CPU checks of a vectors run (plan v3, section 6.3), computed from the stored differences and
states and reported next to the screen results; they never filter anything.

  split_half            the vector from two random halves of the build papers, cosine between them,
                        averaged over the repeats (0.8 = the halves agree, 0.05 = no shared direction);
                        kind ``shuffled`` is the same on sign-flipped differences (the null); subset
                        ``strong`` uses only the build papers with a strong pass (a = 4)
  separation            the share of tune papers of a group (``tune_known``, ``tune_unknown``) whose
                        contrast lies along the vector: ((pos - neg) . v) > 0 (0.5 = chance); ``other`` =
                        ``strong`` when the vector was built from the strong build papers only
  cosine_aggregations   cosine between two aggregations of this run's method (``other`` = the second)
  cosine_methods        cosine between this run's vector and the same aggregation of another run
                        (``other`` = ``<run ref>:<aggregation>``)
  cosine_top_bins       cosine between the mean vector built from the build papers of the highest citation
                        bins only (base.yaml ``vectors.n_top_bins`` of ``prepare.bins``) and the mean vector
                        from all build papers (subset ``top_bins``, ``other`` = the bins, ``n`` = the papers
                        in them): does the direction come from the well-cited papers, or do the rare ones
                        share it?
  cosine_shuffled_real  cosine between a label-shuffled vector and the real mean vector of this run, subset
                        ``before`` (the flipped mean as drawn) and ``after`` (the stored control, its real
                        component removed: 0 up to rounding); ``other`` = ``mean`` (plan v3 sections 1.6, 6.3)
  cosine_layers         cosine between a vector at this layer and the same vector at the next layer
                        (``other`` = that layer's number), for every stored vector, the shuffled ones as the
                        reference for how much any direction carries over between neighbouring layers
Every row is one layer (results.CHECK_COLUMNS).

Memory: the differences (bf16 ``[n_papers, n_layers, d]``: 1.86 GB for 2,840 papers of Qwen3-32B) and the states
(1 GB for 766 tune papers) are read one layer at a time (aggregation.layer_of, a 58 MB float32 slice), never
copied whole: before 2026-10-15 every check copied the tensor in bf16 (the halves, the strong subset, the
sign-flipped differences) and the separation check cast the states to float32 at once (4 GB of transients on the
laptop measurement; the 2,840-paper pilot job was killed for memory at this step). Each check loops over the
layers itself and keeps only ``[n_layers, d]`` vectors, so the peak stays near the stored tensors' own size.
"""

from __future__ import annotations

import pandas as pd
import torch

from ..label.results import KNOWN, UNKNOWN
from .aggregation import (AGGREGATIONS, flip_signs, layer_of, layer_vector, mean_layer, normalised_weights,
                          signed_mean_layer)
from .results import CHECK_COLUMNS, REAL, SHUFFLED, SHUFFLED_AGGREGATION

SUBSET_ALL, SUBSET_STRONG, SUBSET_TOP_BINS = "all", "strong", "top_bins"
BEFORE, AFTER = "before", "after"   # cosine_shuffled_real: the flipped mean as drawn, and the stored control
STATE_GROUPS = {KNOWN: f"tune_{KNOWN}", UNKNOWN: f"tune_{UNKNOWN}"}   # a run before 2026-10-18: tune_target, tune_control
COSINE_LAYERS = "cosine_layers"     # one row per layer and its next layer (``other``): report.py summarises them together


def unit(vector: torch.Tensor) -> torch.Tensor:
    """A ``[n_layers, d]`` vector at unit length per layer (a zero layer stays zero)."""
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine per layer between two ``[n_layers, d]`` vectors."""
    a, b = a.float(), b.float()
    return (a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


def layer_cosines(vector: torch.Tensor) -> torch.Tensor:
    """``[n_layers - 1]``: the cosine between the vector at layer L and at layer L + 1."""
    return cosine(vector[:-1], vector[1:])


def rows_of(diffs: torch.Tensor, idx: list[int] | None) -> int:
    """How many papers a check uses: all of ``diffs``, or the rows ``idx``."""
    return diffs.shape[0] if idx is None else len(idx)


def mean_of(diffs: torch.Tensor, idx: list[int] | None = None) -> torch.Tensor:
    """``[n_layers, d]``: the mean vector of the differences (of the papers ``idx`` only when given), one layer
    at a time (the same arithmetic as aggregation.mean_vector)."""
    w = normalised_weights(rows_of(diffs, idx))
    out = []
    for L in range(diffs.shape[1]):
        x = layer_of(diffs, L)
        out.append(mean_layer(x if idx is None else x[idx], w))
    return torch.stack(out)


def unit_vector(diffs: torch.Tensor, aggregation: str, margins: list[float] | None, taus=None,
                min_share: float | None = None, idx: list[int] | None = None) -> torch.Tensor:
    """The vector of one aggregation of ``diffs`` (of the papers ``idx`` only when given; ``margins`` then
    belong to those papers) at unit length per layer (``taus``, ``min_share``: wmean's)."""
    out = []
    for L in range(diffs.shape[1]):
        x = layer_of(diffs, L)
        out.append(layer_vector(x if idx is None else x[idx], aggregation, margins, taus, min_share))
    return unit(torch.stack(out))


def top_bins_cosine(diffs: torch.Tensor, bins: list[str], top_bins: list[str]) -> tuple[torch.Tensor, int]:
    """``(cosine per layer, n)``: the mean vector of the build papers whose bin is in ``top_bins`` against
    the mean vector of all of them; NaN and 0 when no build paper is in those bins."""
    idx = [i for i, b in enumerate(bins) if b in set(top_bins)]
    if not idx:
        return torch.full((diffs.shape[1],), float("nan")), 0
    return cosine(mean_of(diffs, idx), mean_of(diffs)), len(idx)


def split_half(diffs: torch.Tensor, aggregation: str, margins: list[float] | None, n_repeats: int, seed: int,
               shuffled: bool = False, taus=None, min_share: float | None = None,
               idx: list[int] | None = None) -> torch.Tensor:
    """``[n_repeats, n_layers]`` cosines between the vectors of two random halves of the papers (of the papers
    ``idx`` only when given, ``margins`` then theirs); with ``shuffled`` the differences get random signs
    first (a new flip per repeat). Repeat r draws its halves (and signs) from seed ``seed * 1000 + r``; the
    two half vectors are built one layer at a time and compared once every layer is there."""
    n = rows_of(diffs, idx)
    draws = []                                        # per repeat: (rows of half a, rows of half b, signs or None)
    for r in range(n_repeats):
        g = torch.Generator().manual_seed(seed * 1000 + r)
        signs = flip_signs(n, seed * 1000 + r) if shuffled else None
        perm = torch.randperm(n, generator=g)
        draws.append((perm[: n // 2], perm[n // 2:], signs))
    halves = [([], []) for _ in draws]                # per repeat and half: the vector of every layer so far
    margin_of = (lambda rows: [margins[i] for i in rows.tolist()]) if margins is not None else (lambda rows: None)
    for L in range(diffs.shape[1]):
        x = layer_of(diffs, L)
        if idx is not None:
            x = x[idx]
        for (a, b, signs), (va, vb) in zip(draws, halves):
            if len(a) == 0 or len(b) == 0:
                continue
            xs = x if signs is None else x * signs[:, None]
            va.append(layer_vector(xs[a], aggregation, margin_of(a), taus, min_share))
            vb.append(layer_vector(xs[b], aggregation, margin_of(b), taus, min_share))
    out = []
    for (a, b, _), (va, vb) in zip(draws, halves):
        if len(a) == 0 or len(b) == 0:
            out.append(torch.full((diffs.shape[1],), float("nan")))
        else:
            out.append(cosine(unit(torch.stack(va)), unit(torch.stack(vb))))
    return torch.stack(out)


def separation_rates(pos: torch.Tensor, neg: torch.Tensor, vectors: list[torch.Tensor],
                     idx: list[int] | None = None) -> list[torch.Tensor]:
    """Per vector, per layer: the share of papers (all, or the rows ``idx``) whose contrast (pos - neg) has a
    positive dot product with the vector; the states are read one layer at a time, once for every vector."""
    rates = [[] for _ in vectors]
    for L in range(pos.shape[1]):
        p, q = layer_of(pos, L), layer_of(neg, L)
        if idx is not None:
            p, q = p[idx], q[idx]
        contrast = p - q                                                  # [n_papers, d]
        for v, out in zip(vectors, rates):
            proj = (contrast * v[L].float()[None]).sum(dim=-1)           # [n_papers]
            out.append((proj > 0).float().mean())
    return [torch.stack(r) for r in rates]


def separation_rate(pos: torch.Tensor, neg: torch.Tensor, vector: torch.Tensor,
                    idx: list[int] | None = None) -> torch.Tensor:
    """Per layer, the share of papers whose contrast (pos - neg) has a positive dot product with the vector."""
    return separation_rates(pos, neg, [vector], idx)[0]


def _rows(check: str, method: str, aggregation: str, kind: str, seed: int, subset: str, values: torch.Tensor,
          n: int, other: str = "") -> list[dict]:
    return [{"check": check, "method": method, "aggregation": aggregation, "kind": kind, "seed": int(seed),
             "subset": subset, "layer": L, "value": float(x), "n": int(n), "other": other}
            for L, x in enumerate(values.tolist())]


def shuffled_real_rows(method: str, diffs: torch.Tensor, vectors: list[dict]) -> list[dict]:
    """``cosine_shuffled_real``: per stored shuffled vector and layer, its cosine with the real mean vector
    of ``diffs`` before (the flipped mean, from the stored ``signs``) and after (the stored vector) the real
    component was removed (aggregation.shuffled_vectors)."""
    shuffled = [v for v in vectors if v["kind"] == SHUFFLED]
    signs = [torch.as_tensor(v["signs"], dtype=torch.float32) for v in shuffled]
    n, w = diffs.shape[0], normalised_weights(diffs.shape[0])
    real, flipped = [], [[] for _ in shuffled]
    for L in range(diffs.shape[1]):
        x = layer_of(diffs, L)
        real.append(mean_layer(x, w))
        for s, out in zip(signs, flipped):
            out.append(signed_mean_layer(x, s))
    real, rows = torch.stack(real), []
    for v, f in zip(shuffled, flipped):
        rows += _rows("cosine_shuffled_real", method, SHUFFLED_AGGREGATION, SHUFFLED, v["seed"], BEFORE,
                      cosine(torch.stack(f), real), n, "mean")
        rows += _rows("cosine_shuffled_real", method, SHUFFLED_AGGREGATION, SHUFFLED, v["seed"], AFTER,
                      cosine(v["vector"], real), n, "mean")
    return rows


def layer_rows(method: str, vectors: list[dict], n: int) -> list[dict]:
    """``cosine_layers``: per stored vector and layer L, its cosine with itself at layer L + 1 (``other``)."""
    return [{"check": COSINE_LAYERS, "method": method, "aggregation": v["aggregation"], "kind": v["kind"],
             "seed": int(v["seed"]), "subset": "", "layer": L, "value": float(x), "n": int(n), "other": str(L + 1)}
            for v in vectors for L, x in enumerate(layer_cosines(v["vector"]).tolist())]


def run_checks(method: str, diffs: torch.Tensor, margins: list[float] | None, strong: list[bool] | None,
               states: dict, vectors: list[dict], n_repeats: int, seed: int, aggregations=AGGREGATIONS,
               others: list[tuple[str, list[dict]]] = (), bins: list[str] | None = None,
               top_bins: list[str] = (), taus=None, min_share: float | None = None) -> pd.DataFrame:
    """Every check as one long table. ``vectors``: this run's stored vectors (results.load_vector dicts);
    ``states``: the collected tune states (``pos``, ``neg``, ``groups``); ``strong``: per build paper, a
    strong pass or not; ``others``: ``(run ref, its vectors)`` for the cosines between methods; ``bins``:
    per build paper, its citation bin, and ``top_bins`` the bins of the cosine_top_bins check; ``taus``,
    ``min_share``: the wmean rule (base.yaml vectors)."""
    rows: list[dict] = []
    n = diffs.shape[0]
    if bins is not None and top_bins:
        values, n_top = top_bins_cosine(diffs, bins, list(top_bins))
        rows += _rows("cosine_top_bins", method, "mean", REAL, 0, SUBSET_TOP_BINS, values, n_top, ",".join(top_bins))
    for agg in aggregations:
        rows += _rows("split_half", method, agg, REAL, 0, SUBSET_ALL,
                      split_half(diffs, agg, margins, n_repeats, seed, taus=taus, min_share=min_share).nanmean(dim=0), n_repeats)
    rows += _rows("split_half", method, "mean", SHUFFLED, 0, SUBSET_ALL,
                  split_half(diffs, "mean", None, n_repeats, seed, shuffled=True).nanmean(dim=0), n_repeats)
    strong_idx = [i for i, s in enumerate(strong or []) if s]
    if len(strong_idx) >= 2:
        rows += _rows("split_half", method, "mean", REAL, 0, SUBSET_STRONG,
                      split_half(diffs, "mean", None, n_repeats, seed, idx=strong_idx).nanmean(dim=0), n_repeats)
        rows += _rows("split_half", method, "mean", SHUFFLED, 0, SUBSET_STRONG,
                      split_half(diffs, "mean", None, n_repeats, seed, shuffled=True, idx=strong_idx).nanmean(dim=0), n_repeats)
    if states and len(states.get("paper_ids", [])):
        groups = states.get("groups") or [None] * len(states["paper_ids"])
        strong_vector = unit_vector(diffs, "mean", None, idx=strong_idx) if len(strong_idx) >= 2 else None
        tested = [v["vector"] for v in vectors] + ([strong_vector] if strong_vector is not None else [])
        for group, subset in STATE_GROUPS.items():
            idx = [i for i, g in enumerate(groups) if g == group]
            if not idx:
                continue
            rates = separation_rates(states["pos"], states["neg"], tested, idx)
            for v, rate in zip(vectors, rates):
                rows += _rows("separation", method, v["aggregation"], v["kind"], v["seed"], subset, rate, len(idx))
            if strong_vector is not None:
                rows += _rows("separation", method, "mean", REAL, 0, subset, rates[-1], len(idx), SUBSET_STRONG)
    real = {v["aggregation"]: v for v in vectors if v["kind"] == REAL}
    names = [a for a in aggregations if a in real]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows += _rows("cosine_aggregations", method, a, REAL, 0, "", cosine(real[a]["vector"], real[b]["vector"]), n, b)
    for ref, theirs in others:
        for v in theirs:
            if v["kind"] == REAL and v["aggregation"] in real:
                rows += _rows("cosine_methods", method, v["aggregation"], REAL, 0, "",
                              cosine(real[v["aggregation"]]["vector"], v["vector"]), n, f"{ref}:{v['aggregation']}")
    rows += shuffled_real_rows(method, diffs, vectors)
    rows += layer_rows(method, vectors, n)
    return pd.DataFrame(rows, columns=list(CHECK_COLUMNS))
