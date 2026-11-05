"""What a vectors run (Step 2) leaves for the later stages: the vector files, manifest.csv (every vector
with its kind, seed, the known build papers it came from -- the split column and the citation bins -- and its
natural norm per layer), typical_norm.csv (the typical hidden-state norm per
layer, the unit of the steer stage's alpha), checks.csv, states_tune.pt, build_false_lists.jsonl (the
false lists of every build paper's texts and where they came from), and their loaders.

One method per run, in data/runs/vectors/<group>/<run id>/ (group = ``caa`` for C1, ``open_answer`` for
C2; decision 2026-10-08). A vector file ``vectors_<aggregation>.pt`` (kind real) or
``vectors_shuffled<seed>.pt`` (kind shuffled) holds ``vector`` = float32 ``[n_layers, d_model]`` at unit
length per layer, ``natural_norm`` = float32 ``[n_layers]`` (its length before scaling) and its manifest
row. The steer stage selects vectors by kind, method, aggregation and seed, never by file name.

torch is imported only by the functions that read or write a tensor file, so a stage that reads the tables
(the evaluate stage on a laptop without torch) can import this module.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ...common.files import read_jsonl, save_tensor_atomic
from ...common.runs import read_run_card, resolve_run
from ..label.results import new_group_name
from ..split.results import ALL_BINS

STAGE = "vectors"

MANIFEST_FILE = "manifest.csv"
TYPICAL_NORM_FILE = "typical_norm.csv"
CHECKS_FILE = "checks.csv"
STATES_FILE = "states_tune.pt"      # the tune papers' contrast states (pos, neg) for the separation check
BUILD_FALSE_LISTS_FILE = "build_false_lists.jsonl"   # per build paper: the false lists of its texts and their sources (negatives.py)

KINDS = ("real", "shuffled")        # what a stored vector is: built from the labels, or from sign-flipped diffs
REAL, SHUFFLED = KINDS
SHUFFLED_AGGREGATION = "mean"       # a label-shuffled vector is always the mean of the flipped diffs

MANIFEST_COLUMNS = ("file", "method", "aggregation", "kind", "seed", "n_papers", "groups", "group_column", "bins", "layer",
                    "natural_norm")
TYPICAL_NORM_COLUMNS = ("layer", "typical_norm", "last_prompt", "generated", "n_papers", "n_positions")
CHECK_COLUMNS = ("check", "method", "aggregation", "kind", "seed", "subset", "layer", "value", "n", "other")
BUILD_LIST_KEYS = ("paper_id", "lists", "sources", "bin_window", "over_cap", "et_al_mismatch",
                   "pool_fallback")   # one line of build_false_lists.jsonl; pool_fallback: "dev" or None (negatives.py)
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {MANIFEST_FILE: MANIFEST_COLUMNS, TYPICAL_NORM_FILE: TYPICAL_NORM_COLUMNS,
                   CHECKS_FILE: CHECK_COLUMNS, BUILD_FALSE_LISTS_FILE: BUILD_LIST_KEYS}


# ── vector files ─────────────────────────────────────────────────────────────

def vector_name(kind: str, aggregation: str | None = None, seed: int = 0) -> str:
    """``mean`` for a real vector of that aggregation, ``shuffled3`` for the label-shuffled vector of seed 3."""
    if kind == REAL:
        if not aggregation:
            raise ValueError("a real vector needs its aggregation")
        return aggregation
    if kind == SHUFFLED:
        return f"{SHUFFLED}{int(seed)}"
    raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def vector_file(run_dir: str | Path, name: str) -> Path:
    return Path(run_dir) / f"vectors_{name}.pt"


def save_vector(run_dir: str | Path, vector, natural_norm, method: str, kind: str, aggregation: str, seed: int,
                n_papers: int, **meta) -> Path:
    """Write ``vectors_<name>.pt``: the vector (a ``[n_layers, d]`` tensor) at unit length per layer, its natural
    norm per layer and its manifest fields (``meta``: anything else worth keeping, e.g. the wmean tau)."""
    name = vector_name(kind, aggregation, seed)
    v = vector.float()
    norms = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    f = vector_file(run_dir, name)
    save_tensor_atomic(f, {"name": name, "vector": (v / norms).contiguous(), "natural_norm": natural_norm.float().contiguous(),
                           "method": method, "kind": kind, "aggregation": aggregation, "seed": int(seed),
                           "n_papers": int(n_papers), **meta})      # a killed process never leaves half a vector file
    return f


def vector_files(run_dir: str | Path, aggregations, seeds) -> list[Path]:
    """Every vector file a run with these aggregations and shuffled seeds writes (``vectors_<aggregation>.pt``
    and ``vectors_shuffled<seed>.pt``)."""
    return ([vector_file(run_dir, vector_name(REAL, a)) for a in aggregations]
            + [vector_file(run_dir, vector_name(SHUFFLED, SHUFFLED_AGGREGATION, s)) for s in seeds])


def load_vector(file: str | Path) -> dict:
    """The stored dict of one vector file (``vector`` float32 ``[n_layers, d]`` at unit length, ``natural_norm``
    ``[n_layers]``, ``method``, ``kind``, ``aggregation``, ``seed``, ``n_papers``, ...)."""
    import torch

    d = torch.load(Path(file))
    d["vector"] = d["vector"].float()
    d["natural_norm"] = torch.as_tensor(d["natural_norm"]).float()
    return d


def load_vectors(run: str | Path, kind: str | None = None) -> list[dict]:
    """Every vector of a vectors run (a reference such as ``vectors/caa/<run id>``, or its folder), as the
    stored dicts plus ``file``; with ``kind``, only the real or only the shuffled ones."""
    out = []
    for f in sorted(resolve_run(run).glob("vectors_*.pt")):
        d = load_vector(f)
        if kind is None or d.get("kind") == kind:
            out.append({**d, "file": f.name})
    return out


def bins_label(bins) -> str:
    """How manifest.csv and run.json name the citation bins the known build papers were taken from: ``all`` (None or
    "all") or the bins joined with "," (``0-2,3-4``)."""
    return ALL_BINS if bins is None or (isinstance(bins, str) and bins.lower() == ALL_BINS) else ",".join(bins)


def manifest_rows(file: str, method: str, kind: str, aggregation: str, seed: int, n_papers: int,
                  natural_norm, groups, group_column: str, bins) -> list[dict]:
    """One manifest row per layer of one vector file (``natural_norm``: a ``[n_layers]`` tensor; ``groups``,
    ``group_column`` and ``bins``: which build papers the vector was built from -- the split groups, joined by
    ``+`` (``groups_label``), the split column and the citation bins, see ``bins_label``)."""
    label, which = bins_label(bins), groups_label(groups)
    return [{"file": file, "method": method, "aggregation": aggregation, "kind": kind, "seed": int(seed),
             "n_papers": int(n_papers), "groups": which, "group_column": group_column, "bins": label, "layer": L,
             "natural_norm": float(x)} for L, x in enumerate(natural_norm.tolist())]


def groups_label(groups) -> str:
    """The build groups of a vector in words: ``known+notsure+recalled``."""
    return "+".join(groups)


# ── tables ───────────────────────────────────────────────────────────────────

def load_manifest(run: str | Path) -> pd.DataFrame:
    """manifest.csv: one row per vector file and layer (MANIFEST_COLUMNS)."""
    return pd.read_csv(resolve_run(run) / MANIFEST_FILE)


def natural_norms(run: str | Path, aggregation: str, kind: str = REAL, seed: int = 0) -> dict[int, float]:
    """``{layer: natural norm}`` of one vector of a run, from its manifest."""
    m = load_manifest(run)
    rows = m[(m["kind"] == kind) & (m["aggregation"] == aggregation) & (m["seed"] == seed)]
    if rows.empty:
        raise KeyError(f"{run} has no {kind} vector with aggregation {aggregation!r} and seed {seed}")
    return {int(L): float(x) for L, x in zip(rows["layer"], rows["natural_norm"])}


def load_typical_norm(run: str | Path) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / TYPICAL_NORM_FILE)


def typical_norms(run: str | Path) -> dict[int, float]:
    """``{layer: typical hidden-state norm}`` of a run (the unit of the steer stage's alpha)."""
    t = load_typical_norm(run)
    out = {int(L): float(x) for L, x in zip(t["layer"], t["typical_norm"])}
    if any(math.isnan(x) or x <= 0 for x in out.values()):
        raise ValueError(f"{run}: typical_norm.csv has an empty or zero norm")
    return out


def relative_norms(run: str | Path, aggregation: str) -> dict[int, float]:
    """``{layer: natural norm / typical hidden-state norm}`` of a run's real vector of ``aggregation``: the unit the
    steer stage multiplies (steer/settings.layer_alphas) and the evaluate figures divide by to name a strength."""
    nat, typical = natural_norms(run, aggregation), typical_norms(run)
    return {L: nat[L] / typical[L] for L in nat}


def run_methods(run: str | Path) -> set[str]:
    """The methods of the vectors a run holds (its manifest's ``method``), as the steer stage matches a vectors run to
    the reference method."""
    return set(load_manifest(run)["method"].astype(str))


def load_collected(file: str | Path) -> dict:
    """The stored dict of a collected file (diffs.collect: ``paper_ids``, ``groups``, ``skipped``, ``n_fallback``,
    ``position``, the tensors), or {} without the file. ``groups`` with today's names (a file written before
    2026-10-18 holds ``target`` / ``control``, read as ``known`` / ``unknown``)."""
    import torch

    file = Path(file)
    data = torch.load(file) if file.exists() else {}
    if "groups" in data:
        data["groups"] = [new_group_name(g) for g in data["groups"]]
    return data


def load_states(run: str | Path) -> dict:
    """states_tune.pt: ``paper_ids``, ``groups`` (today's names), ``pos`` and ``neg`` (bf16 ``[n, n_layers, d]``),
    ``position``; {} without the file."""
    return load_collected(resolve_run(run) / STATES_FILE)


def diffs_file(run_dir: str | Path, method: str) -> Path:
    """``diffs_<method>.pt`` of a run folder: the build papers' per-paper differences (git-ignored, about 2.3 GB for
    3,446 papers of a 32B model: only the clone that computed them and the Hugging Face backup hold the file)."""
    return Path(run_dir) / f"diffs_{method}.pt"


def diffs_source(run: str | Path) -> tuple[Path, str]:
    """``(folder, method)`` of the per-paper differences a vectors run was built from: the run it names in
    ``settings.diffs_run`` (a run built from another run's differences, reuse.py), else its own folder; the method
    from the run card (``settings.method``). ValueError when the card lacks the method."""
    run_dir = resolve_run(run)
    settings = (read_run_card(run_dir) or {}).get("settings") or {}
    method = settings.get("method")
    if not method:
        raise ValueError(f"vectors run {run_dir.name} records no settings.method: its differences file cannot be named")
    source = resolve_run(settings["diffs_run"]) if settings.get("diffs_run") else run_dir
    return source, str(method)


def load_diffs(run: str | Path) -> dict:
    """The per-paper differences a vectors run was built from (``diffs_source``, then ``load_collected``): ``paper_ids``,
    ``groups``, ``diff`` (bf16 ``[n_papers, n_layers, d]``, the scaled pos - neg of each build paper), ...; {} when
    the file is not here (git-ignored: fetch it from the backup, docs/offsite_data.md)."""
    source, method = diffs_source(run)
    return load_collected(diffs_file(source, method))


def load_build_false_lists(run: str | Path) -> dict[str, dict]:
    """``{paper_id: record}`` from build_false_lists.jsonl (BUILD_LIST_KEYS: the false lists of that build
    paper's texts, their source papers, the bin window, the cap overruns, the "et al." mismatches, and
    ``pool_fallback`` = "dev" when a list came from the build + tune pool, else None); {} while the file
    is not written."""
    return {r["paper_id"]: r for r in read_jsonl(resolve_run(run) / BUILD_FALSE_LISTS_FILE)}


def load_build_text_papers(run: str | Path) -> set[str]:
    """Every paper whose author list is written in a build text of the run: the build papers in the vectors
    (a record with at least one false list) and the source of every false list (build-part papers, and with
    ``pool_fallback: dev`` tune papers too). A held-out paper that shares an author key with one of them has
    had its authors in the texts the vectors were built from (the evaluate stage's ``no_leak`` variant)."""
    records = load_build_false_lists(run).values()
    return {r["paper_id"] for r in records if r["lists"]} | {s for r in records for s in r["sources"]}


