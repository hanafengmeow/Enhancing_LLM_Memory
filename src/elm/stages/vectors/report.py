"""Writing a vectors run's tables and description: manifest.csv, typical_norm.csv, checks.csv, run.json
(which also rebuilds data/INDEX.md) and README.md."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs
from ...common.provenance import code_changes_lines
from .checks import COSINE_LAYERS
from .results import (BUILD_FALSE_LISTS_FILE, CHECKS_FILE, MANIFEST_COLUMNS, MANIFEST_FILE, REAL, STATES_FILE,
                      TYPICAL_NORM_FILE, groups_label)
from .selection import DEFAULT_GROUPS

COLUMN_MEANINGS = {
    MANIFEST_FILE: "one vector file and one layer: `file`, `method`, `aggregation`, `kind` (real / shuffled), `seed`, `n_papers`, `groups`, `group_column` and `bins` (the build papers the vector came from: the split groups joined by `+`, the split column under which the known ones are known, and `all` or the citation bins), `layer`, `natural_norm` (the vector's length at that layer before it was scaled to 1; a shuffled vector's after its real component was removed)",
    TYPICAL_NORM_FILE: "one layer: `typical_norm` (median hidden-state norm at the last prompt token and the generated positions, pooled: the unit of alpha), `last_prompt`, `generated`, `n_papers`, `n_positions`",
    CHECKS_FILE: "one check at one layer: `check` (split_half / separation / cosine_aggregations / cosine_methods / cosine_top_bins / cosine_shuffled_real / cosine_layers), `method`, `aggregation`, `kind`, `seed`, `subset`, `layer`, `value`, `n`, `other`",
    BUILD_FALSE_LISTS_FILE: "one build paper: `paper_id`, `lists` (the false lists of its texts, shared format), `sources` (the papers they are the teams of), `bin_window`, `over_cap`, `et_al_mismatch` (how the real_team rule had to stretch), `pool_fallback` (`dev` when a list came from the build + tune pool because the build pool ran dry; see `run.json` -> `settings.negatives` for where the lists come from)",
}


def write_manifest(run_dir: str | Path, rows: list[dict]) -> pd.DataFrame:
    m = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    m.to_csv(Path(run_dir) / MANIFEST_FILE, index=False, float_format="%.6g")
    return m


def write_table(run_dir: str | Path, name: str, table: pd.DataFrame) -> Path:
    f = Path(run_dir) / name
    table.to_csv(f, index=False, float_format="%.6g")
    return f


def _norm_table(manifest: pd.DataFrame) -> str:
    """Natural norm per layer, one column per vector file (every 4th layer when there are many)."""
    if manifest.empty:
        return "(no vectors)"
    wide = manifest.pivot_table(index="layer", columns="file", values="natural_norm")
    if len(wide) > 16:
        wide = wide.iloc[::4]
    return wide.round(3).to_string()


def _check_summary(checks: pd.DataFrame) -> str:
    """Mean / min / max over layers (and seeds) per check; the cross-layer cosines in one line per vector kind."""
    if checks is None or checks.empty:
        return "(no checks)"
    t = checks.copy()
    t["other"] = t["other"].where(t["check"] != COSINE_LAYERS, "next layer")
    g = t.groupby(["check", "aggregation", "kind", "subset", "other"], dropna=False)["value"].agg(["mean", "min", "max"])
    return g.round(3).to_string()


def write_readme(run_dir: str | Path, card: dict, manifest: pd.DataFrame, typical: pd.DataFrame | None,
                 checks: pd.DataFrame | None, method: str, diffs_file: str, n_build: int, n_tune: int,
                 n_papers: int | None = None, selection: str = "known papers of the build part") -> Path:
    """``n_build``: the build papers; ``n_papers``: those with at least one false list (in the vectors);
    ``selection``: which build papers, in words (``finish``); ``diffs_file``: the run's own file, or
    ``<diffs run>/diffs_<method>.pt`` when the differences were read from another run (reuse.py)."""
    reused = "/" in diffs_file
    files = [f"| `{f}` | {m} |" for f, m in COLUMN_MEANINGS.items()]
    vectors = sorted(manifest["file"].unique()) if not manifest.empty else []
    lines = [f"# Run `{card['run_id']}` -- Step 2: steering vectors of method `{method}`", "",
             "Written by the code (`elm.stages.vectors.report`). Settings and upstream runs are in `run.json`; how the",
             "method reads its states: `src/elm/stages/vectors/methods/`; the aggregations and the shuffled controls: `aggregation.py`;",
             "the checks: `checks.py`. Every column is defined in `src/elm/stages/vectors/README.md` (Metrics).", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             "## Files", "", "| File | One row is |", "|------|------------|", *files,
             (f"| `{diffs_file}` | the build papers' differences, read from that vectors run (its file, not copied here) |" if reused else
              f"| `{diffs_file}` | the build papers' differences, bf16 `[n_papers, n_layers, d]` with `paper_ids`, `skipped`, `n_fallback` (git-ignored) |"),
             *([f"| `{STATES_FILE}` | the tune papers' `pos` and `neg` states (bf16) with `paper_ids` and `groups`, for the separation check |"]
               if n_tune else []),
             *[f"| `{v}` | `vector` float32 `[n_layers, d]` at unit length per layer, `natural_norm` `[n_layers]`, and its manifest fields |" for v in vectors],
             "", f"Build papers: {n_build} ({selection}), {n_build if n_papers is None else n_papers} of them with "
             f"false lists and so in the vectors; tune papers with states: {n_tune}. The pool the false lists are drawn from "
             "is the whole build part of the split (every group and bin), whatever the selection, so every false list "
             "keeps its bin match.", "",
             "## Natural norm per layer", "", "```", _norm_table(manifest), "```", "",
             "## Checks (mean / min / max over layers)", "", "```", _check_summary(checks), "```", ""]
    if typical is not None and not typical.empty:
        lines += ["## Typical hidden-state norm per layer", "", "```", typical.round(3).to_string(index=False), "```", ""]
    lines += code_changes_lines(card)
    out = Path(run_dir) / "README.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def finish(run_dir: str | Path, method: str, manifest: pd.DataFrame, typical: pd.DataFrame | None, checks: pd.DataFrame | None,
           diffs_file: str, n_build: int, n_tune: int, n_skipped: int, n_fallback: int, wmean_info: dict | None,
           negatives: str = "", leakage: float = float("nan"), n_held_out: int = 0, n_short_lists: int = 0,
           n_papers: int | None = None, n_pool_fallback: int = 0, lists_per_paper: dict[str, int] | None = None,
           bin_distance: dict | None = None, group_column: str = "group", bins: str = "all", groups=DEFAULT_GROUPS,
           checks_run: bool = True) -> dict:
    """The run card (status complete, the counts, where the false lists came from (``negatives``), the
    leakage share of the build texts over the ``n_held_out`` tune and test papers, the build papers with
    fewer false lists than usual, three sentences) and README.md. ``n_build``: the known build papers;
    ``n_papers``: those with at least one false list, the papers behind every vector (default: the
    manifest's `n_papers`, or ``n_build`` without a vector); ``n_pool_fallback``: build papers with a list
    from the build + tune pool; ``lists_per_paper``: how many build papers have 0, 1, 2, 3 false lists;
    ``bin_distance``: negatives.bin_distance_summary (run.json ``false_list_bin_distance``); ``group_column`` and
    ``bins`` (as ``results.bins_label`` names them) and ``groups``: which build papers the vectors were built from, named
    in the sentences and the README (run.json holds them in ``settings``); ``checks_run`` False: a run with
    ``checks: false`` (no tune states, no checks.csv), said in the sentences."""
    if n_papers is None:
        n_papers = int(manifest["n_papers"].max()) if not manifest.empty else n_build
    n_papers = int(n_papers)
    real = sorted(manifest[manifest["kind"] == REAL]["aggregation"].unique()) if not manifest.empty else []
    n_shuffled = int(manifest[manifest["kind"] != REAL]["file"].nunique()) if not manifest.empty else 0
    mean_norm = manifest[(manifest["kind"] == REAL) & (manifest["aggregation"] == "mean")]["natural_norm"]
    sh = ""
    if checks is not None and not checks.empty:
        s = checks[(checks["check"] == "split_half") & (checks["subset"] == "all") & (checks["aggregation"] == "mean")]
        by_kind = s.groupby("kind")["value"].mean()
        sh = " Split-half cosine of the mean vector: " + ", ".join(f"{k} {v:.2f}" for k, v in by_kind.items()) + "."
    leak = (f"leakage share of the build texts over the {n_held_out} tune + test papers {leakage:.3f}"
            if leakage == leakage else "leakage share of the build texts unknown (no tune or test papers)")
    source = {"build_pool": "false lists drawn from the build part only", "measure_items": "false lists of the team items"}.get(negatives, negatives)
    dev = f"{n_pool_fallback} with a list from the build + tune pool"
    distance = bin_distance or {}
    far = (f" The false lists lie on average {distance['mean']:.2f} citation bins from their paper's own bin (at most "
           f"{distance['max']}; lists per distance {distance['counts']})." if distance.get("mean") is not None else "")
    selection = f"{groups_label(groups)} papers of the build part, column `{group_column}`, bins {bins}"
    one_line = (f"method {method}: {len(real)} aggregations + {n_shuffled} shuffled from {n_papers} of {n_build} build papers"
                f" ({selection}; {n_skipped} without false lists, {dev}; {source}; {leak}); mean natural norm {mean_norm.mean():.2f}.{sh}"
                if len(mean_norm) else f"method {method}: no vectors ({n_build} build papers, {selection})")
    sentences = [f"Vectors of method `{method}` were built from {n_papers} of {n_build} build papers ({selection}; {n_skipped} skipped without "
                 f"false lists, {n_short_lists} with fewer than usual, {dev}, {n_fallback} tokenisation fallbacks): aggregations "
                 f"{real} plus {n_shuffled} label-shuffled controls, every vector stored at unit length with its natural norm in manifest.csv.",
                 f"The {source} ({negatives}) are recorded in {BUILD_FALSE_LISTS_FILE}; {leak}.{far} "
                 + (f"wmean used tau {wmean_info.get('tau')} (effective papers {wmean_info.get('n_eff', float('nan')):.1f}, "
                    f"{wmean_info.get('n_missing')} without a margin)." if wmean_info else "No wmean vector was built."),
                 (f"States of {n_tune} tune papers (on their team items' lists) were kept for the separation check.{sh}" if checks_run
                  else "No tune states were kept and no checks were run (vectors.checks false).")]
    card = runs.write_run_card(run_dir, status=runs.COMPLETE, n_papers=n_papers, n_vectors=int(manifest["file"].nunique()) if not manifest.empty else 0,
                               leakage_share_build_texts=None if leakage != leakage else float(leakage), n_held_out_papers=int(n_held_out),
                               n_build_short_lists=int(n_short_lists), n_pool_fallback=int(n_pool_fallback),
                               lists_per_paper={str(k): int(v) for k, v in (lists_per_paper or {}).items()},
                               false_list_bin_distance=distance or None, one_line_result=one_line, result_sentences=sentences)
    write_readme(run_dir, card, manifest, typical, checks, method, diffs_file, n_build, n_tune, n_papers, selection)
    return card
