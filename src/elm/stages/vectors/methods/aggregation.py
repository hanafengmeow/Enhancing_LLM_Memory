"""From per-paper diffs to one steering vector per aggregation (used by every contrast method).

Every vector has shape ``[n_layers, d_model]`` (one direction per layer).
Aggregations of the diffs ``d_i`` (one per build paper):
  mean     plain mean
  wmean    weighted mean; weight = the paper's gap margin made positive
           (``exp(margin)``: a true list the model almost said counts more);
           weight 1 for every paper when no margins are given
  median   element-wise median (robust to a few odd papers)
  pca      first principal component of the centred diffs, per layer, sign
           aligned with the mean and scaled to the mean's norm (a PCA
           direction has no natural length)
"""

from __future__ import annotations

import torch

AGGREGATIONS = ("mean", "wmean", "median", "pca")


def weights_from_margins(paper_ids: list[str], margins: dict[str, float] | None) -> torch.Tensor:
    """exp(margin) per paper (margins are log-probability differences, usually <= 0); 1 when unknown."""
    if not margins:
        return torch.ones(len(paper_ids))
    m = torch.tensor([float(margins.get(pid, 0.0)) for pid in paper_ids])
    m = m - m.max()                     # for numerical safety: the largest weight is 1
    return torch.exp(m)


def aggregate(diffs: torch.Tensor, weights: torch.Tensor | None = None, which=AGGREGATIONS) -> dict[str, torch.Tensor]:
    """``{aggregation: tensor [n_layers, d]}`` from diffs ``[n_papers, n_layers, d]``."""
    x = diffs.float()
    n = x.shape[0]
    if n == 0:
        raise ValueError("no diffs to aggregate")
    out = {}
    mean = x.mean(dim=0)
    if "mean" in which:
        out["mean"] = mean
    if "wmean" in which:
        w = (weights if weights is not None else torch.ones(n)).float()
        w = w / w.sum()
        out["wmean"] = (x * w[:, None, None]).sum(dim=0)
    if "median" in which:
        out["median"] = x.median(dim=0).values if n > 1 else mean.clone()
    if "pca" in which:
        pcs = []
        for layer in range(x.shape[1]):
            xl = x[:, layer, :] - mean[layer]
            if n < 2 or not torch.isfinite(xl).all() or xl.abs().max() == 0:
                pcs.append(mean[layer].clone())
                continue
            _, _, vt = torch.linalg.svd(xl, full_matrices=False)
            pc = vt[0]
            if torch.dot(pc, mean[layer]) < 0:
                pc = -pc
            pcs.append(pc * mean[layer].norm())
        out["pca"] = torch.stack(pcs)
    return out
