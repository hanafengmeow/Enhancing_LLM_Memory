"""Strict read-only loader for label-separated views_v1 cells (hashes, strict zip, model/K, IDs, split/set checks)."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ALL_MODELS = ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b")
ALL_KS = (8, 16, 32)
ALL_CELLS: tuple[tuple[str, int], ...] = tuple((m, k) for m in ALL_MODELS for k in ALL_KS)
REQUIRED_FILES = ("items_enriched.jsonl.gz", "gold_and_meta.jsonl.gz")
ALLOWED_PARTS = frozenset({"build", "tune"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_cell_meta(cdir: Path, model: str, k: int, expected_split: str | None) -> tuple[dict, str, str]:
    comp_f, man_f = cdir / "COMPLETE.json", cdir / "manifest.json"
    if not comp_f.is_file() or not man_f.is_file():
        raise ValueError(f"cell {cdir.name}: missing COMPLETE.json or manifest.json")
    comp = json.loads(comp_f.read_text(encoding="utf-8"))
    man = json.loads(man_f.read_text(encoding="utf-8"))
    if comp.get("status") != "COMPLETE":
        raise ValueError(f"cell {cdir.name}: COMPLETE.json status={comp.get('status')!r} != 'COMPLETE'")
    for label, obj in (("COMPLETE.json", comp), ("manifest.json", man)):
        if obj.get("model") != model:
            raise ValueError(f"cell {cdir.name} {label}: model {obj.get('model')!r} != {model!r}")
        if int(obj.get("k", -1)) != int(k):
            raise ValueError(f"cell {cdir.name} {label}: k {obj.get('k')!r} != {k}")
        if expected_split is not None and obj.get("split_version") != expected_split:
            raise ValueError(f"cell {cdir.name} {label}: split_version {obj.get('split_version')!r} != {expected_split!r}")
    for fn in REQUIRED_FILES:
        fp = cdir / fn
        if not fp.is_file():
            raise ValueError(f"cell {cdir.name}: missing {fn}")
        actual = _sha256_file(fp)
        for label, obj in (("manifest.json", man), ("COMPLETE.json", comp)):
            exp_sha = ((obj.get("files") or {}).get(fn) or {}).get("sha256")
            if not exp_sha or actual != exp_sha:
                raise ValueError(f"cell {cdir.name}/{fn}: sha256 {actual[:12]} != {label} {str(exp_sha)[:12]}")
    return man, str(man.get("split_version") or ""), str(man.get("split_manifest_sha256") or "")


def load_exported_views(views_root: str | Path, cells: tuple[tuple[str, int], ...] = ALL_CELLS,
                        parts: tuple[str, ...] = ("build", "tune"),
                        *, expected_split_version: str | None = None) -> dict[tuple[str, int], list[dict]]:
    """Load complete label-separated views_v1 cells with strict hash, zip, identity, split, and cross-cell checks."""
    if not parts or any(pt not in ALLOWED_PARTS for pt in parts):
        raise ValueError(f"load_exported_views refuses invalid/test parts={parts!r}; allowed={sorted(ALLOWED_PARTS)}")
    vroot = Path(views_root)
    out: dict[tuple[str, int], list[dict]] = {}
    ref_sig: frozenset[tuple[str, str, str]] | None = None
    ref_split: tuple[str, str] | None = None

    for m, k in cells:
        k_int = int(k)
        cdir = vroot / f"{m}_k{k_int}"
        man, s_ver, s_sha = _check_cell_meta(cdir, m, k_int, expected_split_version)
        if ref_split is None:
            ref_split = (s_ver, s_sha)
        elif (s_ver, s_sha) != ref_split:
            raise ValueError(f"cell {cdir.name}: cross-cell split mismatch {(s_ver, s_sha)} != {ref_split}")

        rows: list[dict] = []
        seen: set[str] = set()
        counts = {"build": 0, "tune": 0}
        blks: dict[str, set[str]] = {"build": set(), "tune": set()}
        sig: set[tuple[str, str, str]] = set()
        with gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8") as fi, \
             gzip.open(cdir / "gold_and_meta.jsonl.gz", "rt", encoding="utf-8") as fg:
            for li, lg in zip(fi, fg, strict=True):
                it, gm = json.loads(li), json.loads(lg)
                pid, part, blk = it["paper_id"], it["part"], str(it["block_id"])
                if it.get("model") != m or gm.get("model") != m:
                    raise ValueError(f"{cdir.name} {pid}: row model mismatch ({it.get('model')!r}, {gm.get('model')!r}) != {m!r}")
                if int(it.get("k", -1)) != k_int or int(gm.get("k", -1)) != k_int:
                    raise ValueError(f"{cdir.name} {pid}: row k mismatch ({it.get('k')!r}, {gm.get('k')!r}) != {k_int}")
                if part not in ALLOWED_PARTS or gm.get("part") == "test":
                    raise ValueError(f"{cdir.name} {pid}: forbidden/invalid part ({part!r}, {gm.get('part')!r})")
                if pid != gm["paper_id"] or part != gm["part"] or blk != str(gm["block_id"]):
                    raise ValueError(f"{cdir.name}: misaligned items_enriched vs gold_and_meta on {pid}")
                if pid in seen:
                    raise ValueError(f"{cdir.name}: duplicate paper_id {pid}")
                seen.add(pid)
                counts[part] += 1
                blks[part].add(blk)
                sig.add((pid, part, blk))
                if part in parts:
                    rows.append({
                        "paper_id": pid, "block_id": it["block_id"], "part": part, "citation_bin": gm["citation_bin"],
                        "model": m, "k": k_int, "greedy_text": it["greedy_text"], "greedy_finish": it["greedy_finish"],
                        "gold": gm["gold"], "options": it["options"],
                    })

        if blks["build"] & blks["tune"]:
            raise ValueError(f"{cdir.name}: build/tune block overlap ({len(blks['build'] & blks['tune'])} blocks)")
        if len(seen) != int(man["n_papers"]) or counts != {pt: int(man["counts_by_part"][pt]) for pt in ("build", "tune")}:
            raise ValueError(f"{cdir.name}: paper counts {len(seen)}/{counts} != manifest {man['n_papers']}/{man['counts_by_part']}")
        fsig = frozenset(sig)
        if ref_sig is None:
            ref_sig = fsig
        elif fsig != ref_sig:
            raise ValueError(f"{cdir.name}: cross-cell paper/split/block set mismatch ({len(fsig)} vs {len(ref_sig)})")
        out[(m, k_int)] = rows
    return out
