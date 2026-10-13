"""Per-paper difference vectors ("diffs") of one contrast method, collected for many papers (resumable).

A diff ``d_i`` is the hidden state when the model is in a "knows / recalls"
state minus the hidden state in a "does not know / makes up" state, read at
every layer (``hidden_states[1:]``, i.e. the output of every decoder layer).
One diff per paper; methods/aggregation.py turns them into vectors. How each
method builds its diff: methods/mc_contrast.py and methods/open_names.py.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from .methods import diff_function


def diffs_file(run_dir: str | Path, variant: str) -> Path:
    return Path(run_dir) / f"diffs_{variant}.pt"


def load_diffs(file: str | Path) -> dict:
    """``{"paper_ids": [...], "diffs": float16 tensor [n, n_layers, d], ...}`` or an empty dict."""
    file = Path(file)
    return torch.load(file) if file.exists() else {}


def collect_diffs(model, tokenizer, papers: list[dict], variant: str, run_dir: str | Path,
                  answers: dict[str, str] | None = None, checkpoint_every: int = 25) -> dict:
    """Compute the diff of every paper for one contrast method and save them to
    ``diffs_<variant>.pt`` (float16, [n_papers, n_layers, d]). Resumable: papers
    already in the file are skipped; the file is re-saved every
    ``checkpoint_every`` papers. Papers without a diff (open_names: no matched
    or no hallucinated name) are listed in ``skipped``."""
    file = diffs_file(run_dir, variant)
    data = load_diffs(file)
    ids = list(data.get("paper_ids", []))
    diffs = [d for d in data["diffs"]] if ids else []
    skipped = list(data.get("skipped", []))
    done = set(ids) | set(skipped)
    diff, position = diff_function(variant, model, tokenizer, answers)

    def save():
        out = {"variant": variant, "paper_ids": ids, "skipped": skipped, "position": position,
               "diffs": torch.stack(diffs).to(torch.float16) if diffs else torch.empty(0)}
        tmp = file.with_suffix(".pt.tmp")
        torch.save(out, tmp)
        tmp.replace(file)
        return out

    todo = [p for p in papers if p["paper_id"] not in done]
    print(f"[vectors] variant {variant}: {len(papers)} papers, {len(todo)} to do, {len(ids)} done, {len(skipped)} skipped")
    for i, p in enumerate(tqdm(todo, desc=f"diffs {variant}"), 1):
        d = diff(p)
        if d is None:
            skipped.append(p["paper_id"])
        else:
            ids.append(p["paper_id"])
            diffs.append(d.to(torch.float16))
        if i % checkpoint_every == 0:
            save()
    return save()
