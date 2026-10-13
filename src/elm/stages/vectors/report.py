"""Writing a vectors run's summary: norms.csv (L2 norm of every vector per layer) and README.md."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from .results import NORMS_FILE, NORMS_INDEX


def norms_table(vectors: dict[str, torch.Tensor]) -> pd.DataFrame:
    """One row per layer, one column per vector: the L2 norm."""
    return pd.DataFrame({name: v.float().norm(dim=-1).tolist() for name, v in vectors.items()}).rename_axis(NORMS_INDEX)


def write_norms(run_dir: str | Path, vectors: dict[str, torch.Tensor]) -> pd.DataFrame:
    norms = norms_table(vectors)
    norms.round(4).to_csv(Path(run_dir) / NORMS_FILE)
    return norms


def write_readme(run_dir: str | Path, vectors: dict[str, torch.Tensor], n_diffs: dict, norms: pd.DataFrame) -> Path:
    rows = "\n".join(f"| `vectors_{k}.pt` | `[n_layers, d_model]` float32 |" for k in sorted(vectors))
    text = f"""# Run `{Path(run_dir).name}` -- Step 2: steering vectors

Written by the code (`elm.stages.vectors`). Settings and upstream runs are in `run.json`.
How each vector is built: `src/elm/stages/vectors/methods/` (one file per method) and
`methods/aggregation.py` (mean, wmean, median, pca).

## Files

| File | Content |
|------|---------|
| `diffs_<variant>.pt` | `paper_ids` (list), `diffs` (float16 tensor `[n_papers, n_layers, d_model]`, one difference vector per build paper), `skipped` (papers without a diff), `position` (which token). |
{rows}
| `{NORMS_FILE}` | One row per layer, one column per vector: its L2 norm. |

Diffs per variant: {n_diffs}

Vector names are `<variant>_<aggregation>` (CAA variants one_swap / all_swap; open_names only in a run of its own; aggregations mean / wmean / median / pca),
`random<k>` (random control with the same norm per layer as the first mean vector) and `old_style` (old team's construction).

## Norm per layer

```
{norms.round(2).to_string()}
```
"""
    out = Path(run_dir) / "README.md"
    out.write_text(text, encoding="utf-8")
    return out
