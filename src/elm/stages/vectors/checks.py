"""The CPU checks of a vectors run (plan v3, section 6.3), computed from the stored differences and
states and reported next to the screen results; they never filter anything.

  split_half            the vector from two random halves of the build papers, cosine between them,
                        averaged over the repeats (0.8 = the halves agree, 0.05 = no shared direction);
                        kind ``shuffled`` is the same on sign-flipped differences (the null); subset
                        ``strong`` uses only the build papers with a strong pass (a = 4)
  separation            the share of tune papers of a group (``tune_target``, ``tune_control``) whose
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
"""

from __future__ import annotations

import pandas as pd
import torch

from .aggregation import AGGREGATIONS, aggregate, flip_signs, mean_vector, signed_mean
from .results import CHECK_COLUMNS, REAL, SHUFFLED, SHUFFLED_AGGREGATION

SUBSET_ALL, SUBSET_STRONG, SUBSET_TOP_BINS = "all", "strong", "top_bins"
BEFORE, AFTER = "before", "after"   # cosine_shuffled_real: the flipped mean as drawn, and the stored control
STATE_GROUPS = {"target": "tune_target", "control": "tune_control"}
COSINE_LAYERS = "cosine_layers"     # one row per layer and its next layer (``other``): report.py summarises them together


def top_bins_cosine(diffs: torch.Tensor, bins: list[str], top_bins: list[str]) -> tuple[torch.Tensor, int]:
    """``(cosine per layer, n)``: the mean vector of the build papers whose bin is in ``top_bins`` against
    the mean vector of all of them; NaN and 0 when no build paper is in those bins."""
    idx = [i for i, b in enumerate(bins) if b in set(top_bins)]
    if not idx:
        return torch.full((diffs.shape[1],), float("nan")), 0
    return cosine(mean_vector(diffs[idx]), mean_vector(diffs)), len(idx)


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine per layer between two ``[n_layers, d]`` vectors."""
    a, b = a.float(), b.float()
    return (a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


def layer_cosines(vector: torch.Tensor) -> torch.Tensor:
    """``[n_layers - 1]``: the cosine between the vector at layer L and at layer L + 1."""
    return cosine(vector[:-1], vector[1:])


def unit_vector(diffs: torch.Tensor, aggregation: str, margins: list[float] | None, taus=None,
                min_share: float | None = None) -> torch.Tensor:
    """The vector of one aggregation of ``diffs`` at unit length per layer (``taus``, ``min_share``: wmean's)."""
    v = aggregate(diffs, which=[aggregation], margins=margins, taus=taus, min_share=min_share)[aggregation]["vector"]
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def split_half(diffs: torch.Tensor, aggregation: str, margins: list[float] | None, n_repeats: int, seed: int,
               shuffled: bool = False, taus=None, min_share: float | None = None) -> torch.Tensor:
    """``[n_repeats, n_layers]`` cosines between the vectors of two random halves of the papers; with
    ``shuffled`` the differences get random signs first (a new flip per repeat)."""
    n = diffs.shape[0]
    out = []
    for r in range(n_repeats):
        g = torch.Generator().manual_seed(seed * 1000 + r)
        x = diffs
        if shuffled:
            x = signed_mean_input(diffs, flip_signs(n, seed * 1000 + r))
        perm = torch.randperm(n, generator=g)
        a, b = perm[: n // 2], perm[n // 2:]
        if len(a) == 0 or len(b) == 0:
            out.append(torch.full((diffs.shape[1],), float("nan")))
            continue
        m = (lambda idx: [margins[i] for i in idx.tolist()]) if margins is not None else (lambda idx: None)
        out.append(cosine(unit_vector(x[a], aggregation, m(a), taus, min_share),
                          unit_vector(x[b], aggregation, m(b), taus, min_share)))
    return torch.stack(out)


def signed_mean_input(diffs: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """The differences with paper i multiplied by ``signs[i]`` (kept in the stored dtype)."""
    return diffs * signs.to(diffs.dtype)[:, None, None]


def separation_rate(pos: torch.Tensor, neg: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Per layer, the share of papers whose contrast (pos - neg) has a positive dot product with the vector."""
    v = vector.float()
    proj = ((pos.float() - neg.float()) * v[None]).sum(dim=-1)        # [n_papers, n_layers]
    return (proj > 0).float().mean(dim=0)


def _rows(check: str, method: str, aggregation: str, kind: str, seed: int, subset: str, values: torch.Tensor,
          n: int, other: str = "") -> list[dict]:
    return [{"check": check, "method": method, "aggregation": aggregation, "kind": kind, "seed": int(seed),
             "subset": subset, "layer": L, "value": float(x), "n": int(n), "other": other}
            for L, x in enumerate(values.tolist())]


def shuffled_real_rows(method: str, diffs: torch.Tensor, vectors: list[dict]) -> list[dict]:
    """``cosine_shuffled_real``: per stored shuffled vector and layer, its cosine with the real mean vector
    of ``diffs`` before (the flipped mean, from the stored ``signs``) and after (the stored vector) the real
    component was removed (aggregation.shuffled_vectors)."""
    real, n, rows = mean_vector(diffs), diffs.shape[0], []
    for v in vectors:
        if v["kind"] != SHUFFLED:
            continue
        before = cosine(signed_mean(diffs, torch.as_tensor(v["signs"], dtype=torch.float32)), real)
        rows += _rows("cosine_shuffled_real", method, SHUFFLED_AGGREGATION, SHUFFLED, v["seed"], BEFORE, before, n, "mean")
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
        sd = diffs[strong_idx]
        rows += _rows("split_half", method, "mean", REAL, 0, SUBSET_STRONG, split_half(sd, "mean", None, n_repeats, seed).nanmean(dim=0), n_repeats)
        rows += _rows("split_half", method, "mean", SHUFFLED, 0, SUBSET_STRONG,
                      split_half(sd, "mean", None, n_repeats, seed, shuffled=True).nanmean(dim=0), n_repeats)
    if states and len(states.get("paper_ids", [])):
        groups = states.get("groups") or [None] * len(states["paper_ids"])
        for group, subset in STATE_GROUPS.items():
            idx = [i for i, g in enumerate(groups) if g == group]
            if not idx:
                continue
            pos, neg = states["pos"][idx], states["neg"][idx]
            for v in vectors:
                rows += _rows("separation", method, v["aggregation"], v["kind"], v["seed"], subset,
                              separation_rate(pos, neg, v["vector"]), len(idx))
            if len(strong_idx) >= 2:
                sv = unit_vector(diffs[strong_idx], "mean", None)
                rows += _rows("separation", method, "mean", REAL, 0, subset, separation_rate(pos, neg, sv), len(idx), SUBSET_STRONG)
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
