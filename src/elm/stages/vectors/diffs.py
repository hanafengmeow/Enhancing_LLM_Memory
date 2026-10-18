"""Per-paper contrasts of one method, collected for many papers into one file, resumably.

A method (methods/) gives for one paper ``pos`` and ``neg`` (``[n_layers, d]`` float32) and the number
of tokenisation fallbacks. For the build papers the file keeps ``diff = DIFF_SCALE * (pos - neg)``
(diffs_<method>.pt); for the tune papers it keeps ``pos`` and ``neg`` themselves (states_tune.pt, the
separation check). Tensors are stored in bf16 (the aggregation accumulates in float32); the file is
re-saved every ``checkpoint_every`` papers (through a hidden temporary file of this process and a rename,
common/files.temp_file_for, so a killed job never leaves half a file) and the same call continues where
it stopped.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from tqdm import tqdm

from ...common.files import temp_file_for
from ..label.results import new_group_name
from .methods import method_module
from .results import STATES_FILE

DIFF, POS, NEG = "diff", "pos", "neg"
STORED_DTYPE = torch.bfloat16


def diffs_file(run_dir: str | Path, method: str) -> Path:
    return Path(run_dir) / f"diffs_{method}.pt"


def states_file(run_dir: str | Path) -> Path:
    return Path(run_dir) / STATES_FILE


def load_collected(file: str | Path) -> dict:
    """The stored dict (``paper_ids``, ``groups``, ``skipped``, ``n_fallback``, ``position``, the tensors), or {}.
    ``groups`` with today's names (a file written before 2026-10-18 holds ``target`` / ``control``)."""
    file = Path(file)
    data = torch.load(file) if file.exists() else {}
    if "groups" in data:
        data["groups"] = [new_group_name(g) for g in data["groups"]]
    return data


def no_states() -> dict:
    """The states of a run that keeps none (``checks: false``): no tune paper, no tensor."""
    return {"paper_ids": [], "groups": [], "skipped": [], "n_fallback": 0}


def pending(file: str | Path, papers: list[dict]) -> list[dict]:
    """The papers of ``papers`` that ``file`` holds neither as done nor as skipped: what a resumed run still has
    to compute, known before any model is loaded (a run with nothing pending loads none: pipeline.py)."""
    data = load_collected(file)
    done = set(data.get("paper_ids", [])) | set(data.get("skipped", []))
    return [p for p in papers if p["paper_id"] not in done]


def collect(model, tokenizer, papers: list[dict], method: str, items: dict[str, dict], file: str | Path,
            keep=(DIFF,), checkpoint_every: int = 25) -> dict:
    """Run the method's contrast on every paper not yet in ``file`` and store the tensors named in ``keep``
    (``diff``, ``pos``, ``neg``) as bf16 ``[n_papers, n_layers, d]``, with ``paper_ids``, ``groups`` (the
    papers' ``group`` when they carry one), ``skipped`` (papers without an item), ``n_fallback`` and
    ``position``. Returns the stored dict (tensors in bf16)."""
    module = method_module(method)
    file = Path(file)
    data = load_collected(file)
    if data and data.get("method") not in (None, method):
        raise ValueError(f"{file} holds method {data.get('method')!r}, not {method!r}")
    ids = list(data.get("paper_ids", []))
    groups = list(data.get("groups", [None] * len(ids)))
    skipped = list(data.get("skipped", []))
    n_fallback = int(data.get("n_fallback", 0))
    tensors = {k: [t for t in data[k]] if ids else [] for k in keep}
    done = set(ids) | set(skipped)
    fn = module.contrast_function(model, tokenizer, items)

    def save() -> dict:
        out = {"method": method, "paper_ids": ids, "groups": groups, "skipped": skipped, "n_fallback": n_fallback,
               "position": module.POSITION, "keep": list(keep)}
        for k, ts in tensors.items():
            out[k] = torch.stack(ts).to(STORED_DTYPE) if ts else torch.empty(0, dtype=STORED_DTYPE)
        tmp = temp_file_for(file)
        torch.save(out, tmp)
        os.replace(tmp, file)
        return out

    todo = [p for p in papers if p["paper_id"] not in done]       # the same rule as ``pending``
    print(f"[vectors] {method} {file.name}: {len(papers)} papers, {len(todo)} to do, {len(ids)} done, {len(skipped)} skipped")
    for i, p in enumerate(tqdm(todo, desc=f"{method} {file.stem}"), 1):
        c = fn(p)
        if c is None:
            skipped.append(p["paper_id"])
        else:
            ids.append(p["paper_id"])
            groups.append(p.get("group"))
            n_fallback += int(c.get("fallback", 0))
            c[DIFF] = module.DIFF_SCALE * (c[POS] - c[NEG])
            for k in keep:
                tensors[k].append(c[k].to(STORED_DTYPE))
        if i % checkpoint_every == 0:
            save()
    return save()


def collect_diffs(model, tokenizer, papers: list[dict], method: str, items: dict[str, dict], run_dir: str | Path,
                  checkpoint_every: int = 25) -> dict:
    """The build papers' differences -> diffs_<method>.pt (key ``diff``)."""
    return collect(model, tokenizer, papers, method, items, diffs_file(run_dir, method), (DIFF,), checkpoint_every)


def collect_states(model, tokenizer, papers: list[dict], method: str, items: dict[str, dict], run_dir: str | Path,
                   checkpoint_every: int = 25) -> dict:
    """The tune papers' ``pos`` and ``neg`` states -> states_tune.pt (the separation check)."""
    return collect(model, tokenizer, papers, method, items, states_file(run_dir), (POS, NEG), checkpoint_every)
