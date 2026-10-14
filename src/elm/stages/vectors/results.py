"""What a vectors run (Step 2) leaves for the later stages: the vector files and their loaders.

A vector file ``vectors_<name>.pt`` holds ``{"name", "vector": float32 [n_layers, d_model], ...}``.
Names: ``<method>_<aggregation>`` (e.g. ``one_swap_mean``) and ``random<k>`` (the random control).
"""

from __future__ import annotations

from pathlib import Path

import torch

from ...common.runs import resolve_run

STAGE = "vectors"
NORMS_FILE = "norms.csv"
NORMS_INDEX = "layer"            # norms.csv: one row per layer, one column per vector
# Every fixed column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {NORMS_FILE: (NORMS_INDEX,)}


def vector_file(run_dir: str | Path, name: str) -> Path:
    return Path(run_dir) / f"vectors_{name}.pt"


def save_vector(run_dir: str | Path, name: str, vector: torch.Tensor, meta: dict | None = None) -> Path:
    f = vector_file(run_dir, name)
    torch.save({"name": name, "vector": vector.float().contiguous(), **(meta or {})}, f)
    return f


def load_vector(file: str | Path) -> torch.Tensor:
    return torch.load(Path(file))["vector"].float()


def load_all_vectors(run: str | Path) -> dict[str, torch.Tensor]:
    """Every ``vectors_<name>.pt`` of a vectors run (a reference such as
    ``vectors/caa/<run id>``, or its folder), by name."""
    return {f.stem[len("vectors_"):]: load_vector(f) for f in sorted(resolve_run(run).glob("vectors_*.pt"))}


def caa_vectors(vectors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Only the CAA vectors and the controls: the vectors of a non-CAA method (open_names, "contrast B")
    are left out. The default set of vectors a later stage uses."""
    from .methods import is_caa_or_control
    return {k: v for k, v in vectors.items() if is_caa_or_control(k)}
