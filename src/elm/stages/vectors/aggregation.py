"""From the per-paper differences of one method to one vector per aggregation (plan v3, section 6.2),
and the label-shuffled controls (plan v3, section 1.6).

The differences come in as ``[n_papers, n_layers, d]`` (bf16 on disk); every aggregation works layer by
layer in float32 (fp32 accumulation; a bf16 sum of hundreds of papers would lose digits).
  mean     the plain mean (CAA, ITI, Marks & Tegmark, Arditi et al.)
  wmean    weights exp(c / tau), c = the paper's unsteered margin over all positions (label run,
           ``margin_all``), tau = the smallest of base.yaml ``vectors.wmean_taus`` that keeps the effective
           number of papers (sum w)^2 / sum w^2 at or above ``vectors.wmean_min_share`` of the papers (half);
           when no tau keeps that share the run is refused (WmeanTauError, the share each tau keeps in the
           message; the largest tau was taken silently before 2026-10-21, user: refuse); a paper without a
           margin gets the median margin (counted and reported)
  median   the per-coordinate median (the true median: the mean of the two middle values when n is even)
  pca      centred: every difference scaled to unit length, the mean of those unit differences subtracted,
           the first right singular vector, its sign set to agree with the mean. It is the axis along
           which the papers' differences differ most, after removing their shared mean; it answers
           whether one dominant axis exists apart from the mean, not what the shared direction is (the
           mean answers that). No random sign flips (RepE's): they change nothing in X^T X, and without
           centring the first component is only the mean again. Its natural norm (a direction has none)
           is recorded as the mean absolute projection of the differences onto it
  shuffled each paper's difference times a random +1 or -1 (seeded), then the mean: the same data with
           no true / false meaning; then the component along the real mean vector of the same differences
           is removed at every layer (user, 2026-10-14, audit STE-F1). Without that step the shuffled mean
           keeps (sum of the signs / n) times the real mean: in a simulation with a per-paper cosine of 0.45
           a shuffled vector reached a cosine of 0.38 with the real vector, and pushed at unit length it
           could pass screen B's bar although the real vector works. Its natural norm is its length after
           the removal; checks.py records its cosine with the real vector before and after.
Every vector is returned at its natural length together with that length per layer; results.save_vector
stores it at unit length and keeps the natural norm.
"""

from __future__ import annotations

import torch

AGGREGATIONS = ("mean", "wmean", "median", "pca")


class WmeanTauError(ValueError):
    """No tau of vectors.wmean_taus keeps vectors.wmean_min_share of the papers in the wmean vector."""


def layer_of(diffs: torch.Tensor, layer: int) -> torch.Tensor:
    """``[n_papers, d]`` float32: one layer of the stored bf16 differences (or states), the unit every
    aggregation and every check works in (checks.py reads the tensors one layer at a time: a float32 copy of
    the whole ``[n_papers, n_layers, d]`` tensor would take twice its bf16 size, 3.7 GB for 2,840 papers)."""
    return diffs[:, layer, :].float()


def norms(vector: torch.Tensor) -> torch.Tensor:
    """The natural norm per layer of a ``[n_layers, d]`` vector."""
    return vector.float().norm(dim=-1)


# ── one layer at a time ─────────────────────────────────────────────────────
# The arithmetic of every aggregation on one layer ``x`` (``layer_of``: ``[n, d]`` float32). The functions below
# them stack these over the layers; checks.py calls them on halves and subsets of the papers.

def normalised_weights(n: int, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``[n]``: the weights of the papers scaled to sum 1 (equal weights without ``weights``)."""
    w = (torch.ones(n) if weights is None else weights.float()).reshape(-1)
    if w.numel() != n:
        raise ValueError(f"{w.numel()} weights for {n} papers")
    return w / w.sum()


def mean_layer(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``[d]``: the weighted sum of the rows of ``x`` (``w`` from ``normalised_weights``), accumulated in float32."""
    return (x * w[:, None]).sum(dim=0)


def median_layer(x: torch.Tensor) -> torch.Tensor:
    """``[d]``: the per-coordinate median of the rows of ``x``, the true median for even counts."""
    n = x.shape[0]
    s = x.sort(dim=0).values
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def pca_layer(x: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(direction [d] at unit length, natural norm, a scalar)``: the first principal component of the centred
    unit rows of ``x`` (``pca_vector``), its sign set to agree with ``mean`` (``[d]``, the layer's mean vector)."""
    n = x.shape[0]
    unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    centred = unit - unit.mean(dim=0, keepdim=True)
    if n < 2 or not torch.isfinite(centred).all() or centred.abs().max() == 0:
        pc = mean / mean.norm().clamp_min(1e-12)
    else:
        _, _, vt = torch.linalg.svd(centred, full_matrices=False)
        pc = vt[0]
        if torch.dot(pc, mean) < 0:
            pc = -pc
    return pc, (x @ pc).abs().mean()


def signed_mean_layer(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """``[d]``: the mean of the rows of ``x`` after multiplying row i by ``signs[i]`` (+1 / -1)."""
    return (x * signs.float()[:, None]).mean(dim=0)


def layer_vector(x: torch.Tensor, aggregation: str, margins: list[float] | None = None, taus=None,
                 min_share: float | None = None) -> torch.Tensor:
    """``[d]``: the vector of one aggregation of the rows of ``x`` at its natural length, the same arithmetic
    ``aggregate`` applies to that layer (``margins``, ``taus``, ``min_share``: wmean's rule; without margins
    every paper weighs the same)."""
    n = x.shape[0]
    mean = mean_layer(x, normalised_weights(n))
    if aggregation == "mean":
        return mean
    if aggregation == "wmean":
        if taus is None or min_share is None:
            raise ValueError("the wmean aggregation needs taus and min_share (base.yaml vectors.wmean_taus, vectors.wmean_min_share)")
        w = torch.ones(n) if margins is None else wmean_weights(margins, taus, min_share)["weights"]
        return mean_layer(x, normalised_weights(n, w))
    if aggregation == "median":
        return median_layer(x)
    if aggregation == "pca":
        pc, nat = pca_layer(x, mean)
        return pc * nat
    raise ValueError(f"unknown aggregation {aggregation!r}; choose from {AGGREGATIONS}")


# ── the four aggregations ───────────────────────────────────────────────────

def mean_vector(diffs: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``[n_layers, d]``: the (weighted) mean of the differences, accumulated in float32 per layer."""
    w = normalised_weights(diffs.shape[0], weights)
    return torch.stack([mean_layer(layer_of(diffs, L), w) for L in range(diffs.shape[1])])


def effective_n(weights: torch.Tensor) -> float:
    """(sum w)^2 / sum w^2: how many papers the weights amount to."""
    w = weights.float()
    return float(w.sum() ** 2 / (w ** 2).sum())


def wmean_weights(margins: list[float], taus, min_share: float) -> dict:
    """``{"weights", "tau", "n_eff", "n_missing"}`` for the ``wmean`` vector from the papers' unsteered
    margins (NaN or None = missing: replaced by the median of the known ones). ``taus`` are tried in order
    (base.yaml ``vectors.wmean_taus``); the first that keeps the effective number of papers at or above
    ``min_share`` of them wins (``vectors.wmean_min_share``). When none does the vector is refused
    (WmeanTauError names the share each tau keeps): a wmean resting on a handful of papers would be recorded as
    if the rule held (before 2026-10-21 the largest tau was taken silently)."""
    c = torch.tensor([float("nan") if m is None else float(m) for m in margins], dtype=torch.float32)
    known = c[~torch.isnan(c)]
    n_missing = int(torch.isnan(c).sum())
    if known.numel() == 0:
        return {"weights": torch.ones(c.numel()), "tau": None, "n_eff": float(c.numel()), "n_missing": n_missing}
    c = torch.where(torch.isnan(c), known.median(), c)
    c = c - c.max()                                   # the largest weight is 1: no overflow
    shares = {}
    for tau in taus:
        w = torch.exp(c / float(tau))
        n_eff = effective_n(w)
        shares[float(tau)] = n_eff / c.numel()
        if n_eff >= float(min_share) * c.numel():
            return {"weights": w, "tau": float(tau), "n_eff": n_eff, "n_missing": n_missing}
    kept = ", ".join(f"tau {t:g}: {s:.1%}" for t, s in shares.items())
    raise WmeanTauError(f"no tau of vectors.wmean_taus keeps {float(min_share):.0%} of the {c.numel()} papers in the wmean "
                        f"(the effective number of papers (sum w)^2 / sum w^2 as a share of them: {kept}): the margins "
                        "spread wider than the taus; add a larger tau to base.yaml vectors.wmean_taus or lower "
                        "vectors.wmean_min_share, with the user. Refused rather than taking the largest tau silently.")


def median_vector(diffs: torch.Tensor) -> torch.Tensor:
    """``[n_layers, d]``: the per-coordinate median, the true median for even counts."""
    return torch.stack([median_layer(layer_of(diffs, L)) for L in range(diffs.shape[1])])


def pca_vector(diffs: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(direction [n_layers, d] at unit length, natural norm [n_layers])``: per layer, the first
    principal component of the centred unit differences (each difference scaled to length 1, then
    their mean subtracted), the first right singular vector of that matrix, its sign set to agree with
    the mean (an axis orthogonal to the mean gets a sign that carries little meaning). It is the axis
    along which the papers' differences differ most, after removing their shared mean; it answers
    whether one dominant axis exists apart from the mean, not what the shared direction is. The natural
    norm = the mean absolute projection of the differences onto the direction. With fewer than two
    papers, or when every centred difference is zero, the direction is the mean's."""
    dirs, nat = [], []
    for L in range(diffs.shape[1]):
        pc, n = pca_layer(layer_of(diffs, L), mean[L])
        dirs.append(pc)
        nat.append(n)
    return torch.stack(dirs), torch.stack(nat)


# ── the shuffled control ────────────────────────────────────────────────────

def flip_signs(n: int, seed: int) -> torch.Tensor:
    """``n`` random signs (+1 / -1), the same for the same seed."""
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, 2, (n,), generator=g).float() * 2 - 1


def signed_mean(diffs: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """``[n_layers, d]``: the mean of the differences after multiplying paper i by ``signs[i]`` (+1 / -1)."""
    return torch.stack([signed_mean_layer(layer_of(diffs, L), signs) for L in range(diffs.shape[1])])


def without_direction(vector: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """``[n_layers, d]``: ``vector`` minus its component along ``direction``, layer by layer, so its cosine with
    ``direction`` is 0 at every layer (a layer where ``direction`` is zero keeps ``vector`` as it is)."""
    v = vector.float()
    unit = direction.float() / direction.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v - (v * unit).sum(dim=-1, keepdim=True) * unit


def shuffled_vectors(diffs: torch.Tensor, seeds, real_mean: torch.Tensor) -> dict[int, dict]:
    """``{seed: {"vector", "natural_norm", "signs"}}``: one label-shuffled vector per seed, the mean of the
    sign-flipped differences with the component along ``real_mean`` (the real mean vector of the same
    differences, ``[n_layers, d]``) removed at every layer; ``natural_norm`` is its length after the removal.
    With one paper the flipped mean is plus or minus the real mean itself, so nothing is left (length 0)."""
    out = {}
    for seed in seeds:
        signs = flip_signs(diffs.shape[0], seed)
        v = without_direction(signed_mean(diffs, signs), real_mean)
        out[int(seed)] = {"vector": v, "natural_norm": norms(v), "signs": signs}
    return out


# ── all at once ─────────────────────────────────────────────────────────────

def aggregate(diffs: torch.Tensor, which=AGGREGATIONS, margins: list[float] | None = None, taus=None,
              min_share: float | None = None) -> dict[str, dict]:
    """``{aggregation: {"vector": [n_layers, d] at its natural length, "natural_norm": [n_layers], ...info}}``.
    ``margins`` (one per paper, the label run's ``margin_all``) are needed for ``wmean``; without them
    every paper weighs the same and the info says so. ``wmean`` also needs ``taus`` and ``min_share``
    (base.yaml ``vectors.wmean_taus``, ``vectors.wmean_min_share``). Nothing here is random: the sign flips
    belong to the shuffled controls (``shuffled_vectors``)."""
    if diffs.dim() != 3 or diffs.shape[0] == 0:
        raise ValueError(f"diffs must be [n_papers, n_layers, d] with at least one paper, got {tuple(diffs.shape)}")
    unknown = [a for a in which if a not in AGGREGATIONS]
    if unknown:
        raise ValueError(f"unknown aggregations {unknown}; choose from {AGGREGATIONS}")
    if "wmean" in which and (taus is None or min_share is None):
        raise ValueError("the wmean aggregation needs taus and min_share (base.yaml vectors.wmean_taus, vectors.wmean_min_share)")
    out: dict[str, dict] = {}
    mean = mean_vector(diffs)
    if "mean" in which:
        out["mean"] = {"vector": mean, "natural_norm": norms(mean)}
    if "wmean" in which:
        if margins is None:
            w = {"weights": torch.ones(diffs.shape[0]), "tau": None, "n_eff": float(diffs.shape[0]), "n_missing": diffs.shape[0]}
        else:
            w = wmean_weights(margins, taus, min_share)
        v = mean_vector(diffs, w["weights"])
        out["wmean"] = {"vector": v, "natural_norm": norms(v), "tau": w["tau"], "n_eff": w["n_eff"], "n_missing": w["n_missing"]}
    if "median" in which:
        v = median_vector(diffs)
        out["median"] = {"vector": v, "natural_norm": norms(v)}
    if "pca" in which:
        direction, nat = pca_vector(diffs, mean)
        out["pca"] = {"vector": direction * nat[:, None], "natural_norm": nat, "centred": True}
    return out
