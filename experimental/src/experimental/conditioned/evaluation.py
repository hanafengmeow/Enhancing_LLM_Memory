"""The answer-free evaluation of the two trained pushes: free generation (greedy) on every known tune paper under each
setting, the gold never read here.

    base             no push
    constant         the constant push
    map              the map's push from the paper's own question state
    map_shuffled     the map's push from a donor's state (another tune paper of the same field and citation bin, another
                     author block), the paper's own question unchanged
    map_matched      the donor's push rescaled to the length of the paper's own push (direction, not dose)
    map_random       a random direction (seeded per paper) at the length of the paper's own push
    constant_random  a random direction at the constant push's length
    constant_scaled  the constant push's direction rescaled to the length of the paper's own map push (the map may push
                     harder than the constant: this separates the map's length from its direction; added 2026-11-17
                     after the map's first epoch reached the cap while the constant stayed near half of it)

A paper without a donor has no map_shuffled or map_matched row; a donor push of length 0 gives no map_matched row
(recorded, never a fallback).
"""

from __future__ import annotations

import hashlib
import random

import torch

SETTINGS = ("base", "constant", "map", "map_shuffled", "map_matched", "map_random", "constant_random", "constant_scaled")


def donors(papers: list[dict], seed: int) -> dict[str, str | None]:
    """Each paper's donor: a seeded draw among the other papers of its field and citation bin in another author block."""
    out = {}
    for p in papers:
        cand = sorted(q["paper_id"] for q in papers if q["paper_id"] != p["paper_id"] and q["field"] == p["field"]
                      and q["citation_bin"] == p["citation_bin"] and q["block_id"] != p["block_id"])
        out[p["paper_id"]] = random.Random(f"{seed}-{p['paper_id']}").choice(cand) if cand else None
    return out


def random_unit(paper_id: str, d: int, seed: int) -> torch.Tensor:
    """A random direction of length 1, the same for the same paper and seed on any machine."""
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{seed}-{paper_id}".encode()).digest()[:4], "little"))
    v = torch.randn(d, generator=g)
    return v / v.norm()


@torch.no_grad()
def setting_pushes(papers: list[dict], states: torch.Tensor, constant, mapping, seed: int) -> dict[str, dict]:
    """{setting: {"rows": [paper index], "vectors": [rows, d] or None, "donors": [...], "norms": [...]}}."""
    idx = {p["paper_id"]: i for i, p in enumerate(papers)}
    own = mapping(states)
    const = constant(states)
    d = states.shape[1]
    don = donors(papers, seed)
    out = {"base": {"rows": list(range(len(papers))), "vectors": None}}
    out["constant"] = {"rows": list(range(len(papers))), "vectors": const}
    out["map"] = {"rows": list(range(len(papers))), "vectors": own}
    sh_rows, sh_vec, m_rows, m_vec, sh_don, m_don = [], [], [], [], [], []
    for i, p in enumerate(papers):
        dn = don[p["paper_id"]]
        if dn is None:
            continue
        v = own[idx[dn]]
        sh_rows.append(i), sh_vec.append(v), sh_don.append(dn)
        if float(v.norm()) > 0:
            m_rows.append(i), m_vec.append(v * own[i].norm() / v.norm()), m_don.append(dn)
    out["map_shuffled"] = {"rows": sh_rows, "vectors": torch.stack(sh_vec) if sh_vec else None, "donors": sh_don}
    out["map_matched"] = {"rows": m_rows, "vectors": torch.stack(m_vec) if m_vec else None, "donors": m_don}
    units = torch.stack([random_unit(p["paper_id"], d, seed).to(own.device) for p in papers])
    out["map_random"] = {"rows": list(range(len(papers))), "vectors": units * own.norm(dim=-1, keepdim=True)}
    out["constant_random"] = {"rows": list(range(len(papers))), "vectors": units * const.norm(dim=-1, keepdim=True)}
    cn = const.norm(dim=-1, keepdim=True)
    rows = [i for i in range(len(papers)) if float(cn[i]) > 0]          # a zero constant has no direction: no row
    out["constant_scaled"] = {"rows": rows, "vectors": (const[rows] / cn[rows]) * own[rows].norm(dim=-1, keepdim=True)
                              if rows else None}
    return out
