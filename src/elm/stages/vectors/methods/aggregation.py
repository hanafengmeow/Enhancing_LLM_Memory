"""From the per-paper differences of one method to one vector per aggregation (plan v3, section 6.2),
and the label-shuffled differences behind the shuffled controls.

The differences come in as ``[n_papers, n_layers, d]`` (bf16 on disk); every aggregation works layer by
layer in float32 (fp32 accumulation; a bf16 sum of hundreds of papers would lose digits).
  mean     the plain mean (CAA, ITI, Marks & Tegmark, Arditi et al.)
  wmean    weights exp(c / tau), c = the paper's unsteered margin over all positions (label run,
           ``margin_all``), tau = the smallest of the candidates that keeps the effective number of
           papers (sum w)^2 / sum w^2 at or above half the papers; a paper without a margin gets the
           median margin (counted and reported)
  median   the per-coordinate median (the true median: the mean of the two middle values when n is even)
  pca      centred: every difference scaled to unit length, the mean of those unit differences subtracted,
           the first right singular vector, its sign set to agree with the mean. It is the axis along
           which the papers' differences differ most, after removing their shared mean; it answers
           whether one dominant axis exists apart from the mean, not what the shared direction is (the
           mean answers that). No random sign flips (RepE's): they change nothing in X^T X, and without
           centring the first component is only the mean again. Its natural norm (a direction has none)
           is recorded as the mean absolute projection of the differences onto it
  shuffled each paper's difference times a random +1 or -1 (seeded), then the mean: the same data with
           no true / false meaning (the label-shuffled control; the sign flips belong here)
Every vector is returned at its natural length together with that length per layer; results.save_vector
stores it at unit length and keeps the natural norm.
"""

from __future__ import annotations

import torch

AGGREGATIONS = ("mean", "wmean", "median", "pca")
WMEAN_TAUS = (0.5, 1.0, 2.0)          # tried in this order; the smallest that keeps n_eff >= half wins
MIN_EFFECTIVE_SHARE = 0.5


def _layer(diffs: torch.Tensor, layer: int) -> torch.Tensor:
    return diffs[:, layer, :].float()


def norms(vector: torch.Tensor) -> torch.Tensor:
    """The natural norm per layer of a ``[n_layers, d]`` vector."""
    return vector.float().norm(dim=-1)


# ── the four aggregations ───────────────────────────────────────────────────

def mean_vector(diffs: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``[n_layers, d]``: the (weighted) mean of the differences, accumulated in float32 per layer."""
    n, n_layers = diffs.shape[0], diffs.shape[1]
    w = (torch.ones(n) if weights is None else weights.float()).reshape(-1)
    if w.numel() != n:
        raise ValueError(f"{w.numel()} weights for {n} papers")
    w = w / w.sum()
    return torch.stack([(_layer(diffs, L) * w[:, None]).sum(dim=0) for L in range(n_layers)])


def effective_n(weights: torch.Tensor) -> float:
    """(sum w)^2 / sum w^2: how many papers the weights amount to."""
    w = weights.float()
    return float(w.sum() ** 2 / (w ** 2).sum())


def wmean_weights(margins: list[float], taus=WMEAN_TAUS, min_share: float = MIN_EFFECTIVE_SHARE) -> dict:
    """``{"weights", "tau", "n_eff", "n_missing"}`` for the ``wmean`` vector from the papers' unsteered
    margins (NaN or None = missing: replaced by the median of the known ones). The largest tau is
    used when none keeps the effective number of papers at or above ``min_share`` of them."""
    c = torch.tensor([float("nan") if m is None else float(m) for m in margins], dtype=torch.float32)
    known = c[~torch.isnan(c)]
    n_missing = int(torch.isnan(c).sum())
    if known.numel() == 0:
        return {"weights": torch.ones(c.numel()), "tau": None, "n_eff": float(c.numel()), "n_missing": n_missing}
    c = torch.where(torch.isnan(c), known.median(), c)
    c = c - c.max()                                   # the largest weight is 1: no overflow
    chosen, w = None, None
    for tau in taus:
        w = torch.exp(c / float(tau))
        chosen = float(tau)
        if effective_n(w) >= min_share * c.numel():
            break
    return {"weights": w, "tau": chosen, "n_eff": effective_n(w), "n_missing": n_missing}


def median_vector(diffs: torch.Tensor) -> torch.Tensor:
    """``[n_layers, d]``: the per-coordinate median, the true median for even counts."""
    n, n_layers = diffs.shape[0], diffs.shape[1]
    out = []
    for L in range(n_layers):
        s = _layer(diffs, L).sort(dim=0).values
        out.append(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)
    return torch.stack(out)


def pca_vector(diffs: torch.Tensor, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(direction [n_layers, d] at unit length, natural norm [n_layers])``: per layer, the first
    principal component of the centred unit differences (each difference scaled to length 1, then
    their mean subtracted), the first right singular vector of that matrix, its sign set to agree with
    the mean (an axis orthogonal to the mean gets a sign that carries little meaning). It is the axis
    along which the papers' differences differ most, after removing their shared mean; it answers
    whether one dominant axis exists apart from the mean, not what the shared direction is. The natural
    norm = the mean absolute projection of the differences onto the direction. With fewer than two
    papers, or when every centred difference is zero, the direction is the mean's."""
    n, n_layers = diffs.shape[0], diffs.shape[1]
    dirs, nat = [], []
    for L in range(n_layers):
        x = _layer(diffs, L)
        unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        centred = unit - unit.mean(dim=0, keepdim=True)
        if n < 2 or not torch.isfinite(centred).all() or centred.abs().max() == 0:
            pc = mean[L] / mean[L].norm().clamp_min(1e-12)
        else:
            _, _, vt = torch.linalg.svd(centred, full_matrices=False)
            pc = vt[0]
            if torch.dot(pc, mean[L]) < 0:
                pc = -pc
        dirs.append(pc)
        nat.append((x @ pc).abs().mean())
    return torch.stack(dirs), torch.stack(nat)


# ── the shuffled control ────────────────────────────────────────────────────

def flip_signs(n: int, seed: int) -> torch.Tensor:
    """``n`` random signs (+1 / -1), the same for the same seed."""
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, 2, (n,), generator=g).float() * 2 - 1


def signed_mean(diffs: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """``[n_layers, d]``: the mean of the differences after multiplying paper i by ``signs[i]`` (+1 / -1)."""
    n_layers = diffs.shape[1]
    return torch.stack([(_layer(diffs, L) * signs.float()[:, None]).mean(dim=0) for L in range(n_layers)])


# ── all at once ─────────────────────────────────────────────────────────────

def aggregate(diffs: torch.Tensor, which=AGGREGATIONS, margins: list[float] | None = None,
              taus=WMEAN_TAUS) -> dict[str, dict]:
    """``{aggregation: {"vector": [n_layers, d] at its natural length, "natural_norm": [n_layers], ...info}}``.
    ``margins`` (one per paper, the label run's ``margin_all``) are needed for ``wmean``; without them
    every paper weighs the same and the info says so. Nothing here is random: the sign flips belong to
    the shuffled controls (``shuffled_vectors``)."""
    if diffs.dim() != 3 or diffs.shape[0] == 0:
        raise ValueError(f"diffs must be [n_papers, n_layers, d] with at least one paper, got {tuple(diffs.shape)}")
    out: dict[str, dict] = {}
    mean = mean_vector(diffs)
    if "mean" in which:
        out["mean"] = {"vector": mean, "natural_norm": norms(mean)}
    if "wmean" in which:
        if margins is None:
            w = {"weights": torch.ones(diffs.shape[0]), "tau": None, "n_eff": float(diffs.shape[0]), "n_missing": diffs.shape[0]}
        else:
            w = wmean_weights(margins, taus)
        v = mean_vector(diffs, w["weights"])
        out["wmean"] = {"vector": v, "natural_norm": norms(v), "tau": w["tau"], "n_eff": w["n_eff"], "n_missing": w["n_missing"]}
    if "median" in which:
        v = median_vector(diffs)
        out["median"] = {"vector": v, "natural_norm": norms(v)}
    if "pca" in which:
        direction, nat = pca_vector(diffs, mean)
        out["pca"] = {"vector": direction * nat[:, None], "natural_norm": nat, "centred": True}
    unknown = [a for a in which if a not in AGGREGATIONS]
    if unknown:
        raise ValueError(f"unknown aggregations {unknown}; choose from {AGGREGATIONS}")
    return out


def shuffled_vectors(diffs: torch.Tensor, seeds) -> dict[int, dict]:
    """``{seed: {"vector", "natural_norm", "signs"}}``: one label-shuffled vector per seed."""
    out = {}
    for seed in seeds:
        signs = flip_signs(diffs.shape[0], seed)
        v = signed_mean(diffs, signs)
        out[int(seed)] = {"vector": v, "natural_norm": norms(v), "signs": signs}
    return out
