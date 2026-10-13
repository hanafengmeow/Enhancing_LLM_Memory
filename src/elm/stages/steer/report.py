"""Writing a steer run's summary: comparison.csv, comparison_by_bin.csv, run.json (which also rebuilds
data/INDEX.md) and README.md."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs
from .results import BASELINE, BINS_FILE, COMPARISON_FILE, LAYER_COLUMNS, LAYER_FILE, RESULTS_FILE, SCORES_FILE


def _agg(g: pd.DataFrame) -> dict:
    return {"n": len(g), "open_perfect_%": 100 * g["perfect"].mean(), "mean_hr2": g["hr2"].mean(),
            "mean_hr4": g["hr4"].mean(), "mean_hr5": g["hr5"].mean(), "mean_m": g["m"].mean(),
            "mean_h": g["h"].mean(), "mean_n_names": g["n_names"].mean(),
            "mean_logp_true": g["logp_true_total"].mean()}


def summarize_steer(run_dir: str | Path) -> pd.DataFrame:
    """comparison.csv: one row per (vector, layer, alpha) with the baseline's
    numbers next to it; comparison_by_bin.csv: the same per citation bin."""
    run_dir = Path(run_dir)
    df = pd.read_json(run_dir / RESULTS_FILE, lines=True, dtype={"paper_id": str})
    if df.empty:
        return df
    keys = ["vector", "layer", "alpha"]
    rows = [{**dict(zip(keys, k)), **_agg(g)} for k, g in df.groupby(keys, sort=True)]
    comp = pd.DataFrame(rows)
    base = comp[comp["vector"] == BASELINE].iloc[0] if (comp["vector"] == BASELINE).any() else None
    if base is not None:
        comp["d_perfect_%"] = comp["open_perfect_%"] - base["open_perfect_%"]
        comp["d_hr2"] = comp["mean_hr2"] - base["mean_hr2"]
        comp["d_logp_true"] = comp["mean_logp_true"] - base["mean_logp_true"]
    comp = comp.sort_values(["d_hr2" if base is not None else "mean_hr2", "vector", "layer", "alpha"])
    comp.round(4).to_csv(run_dir / COMPARISON_FILE, index=False)
    by_bin = pd.DataFrame([{**dict(zip(keys + ["citation_bin"], k)), **_agg(g)}
                           for k, g in df.groupby(keys + ["citation_bin"], sort=True)])
    by_bin.round(4).to_csv(run_dir / BINS_FILE, index=False)

    best = comp[comp["vector"] != BASELINE].iloc[0] if (comp["vector"] != BASELINE).any() else None
    card = runs.read_run_card(run_dir) or {}
    one_line = (f"baseline perfect {base['open_perfect_%']:.1f}% / HR2 {base['mean_hr2']:.3f}; " if base is not None else "") + (
        f"best: {best['vector']} L{int(best['layer'])} a{best['alpha']:g} -> perfect {best['open_perfect_%']:.1f}% / HR2 {best['mean_hr2']:.3f}"
        if best is not None else "no steered settings yet")
    n_papers = df["paper_id"].nunique()
    sentences = [f"{n_papers} papers of the {card.get('settings', {}).get('split', '?')} split, "
                 f"{comp.shape[0]} settings (vector x layer x alpha, plus the alpha-0 baseline)."]
    if base is not None:
        sentences.append(f"Without steering the model gives the exact list for {base['open_perfect_%']:.1f}% and has mean HR2 {base['mean_hr2']:.3f} "
                         f"and mean log p(true list) {base['mean_logp_true']:.1f}.")
    if best is not None:
        sentences.append(f"The best setting by HR2 is vector `{best['vector']}` at layer {int(best['layer'])} with alpha {best['alpha']:g}: "
                         f"perfect {best['open_perfect_%']:.1f}%, HR2 {best['mean_hr2']:.3f}, log p(true) {best['mean_logp_true']:.1f} "
                         f"(change vs baseline: {best.get('d_hr2', float('nan')):+.3f} HR2).")
    card = runs.write_run_card(run_dir, n_papers=n_papers, n_settings=int(comp.shape[0]), status="complete",
                               one_line_result=one_line, result_sentences=sentences)
    _write_readme(run_dir, card, comp)
    return comp


def _write_readme(run_dir: Path, card: dict, comp: pd.DataFrame) -> None:
    lines = [f"# Run `{card['run_id']}` -- Step 3: steering", "",
             "Written by the code (`elm.stages.steer.report`). Settings are in `run.json`; the vectors come from the vectors run named in `upstream_runs`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             "## Files", "", "| File | One line / row is |", "|------|-------------------|",
             f"| `{RESULTS_FILE}` | one paper answered under one setting (vector, layer, alpha) |",
             f"| `{COMPARISON_FILE}` | one setting, all papers together; sorted by the change in HR2 (most improved first) |",
             f"| `{BINS_FILE}` | one setting x one citation bin |", "",
             f"### Columns of `{RESULTS_FILE}`", "", "| Key | Meaning |", "|-----|---------|",
             "| `vector` | Name of the steering vector (`none` = baseline without steering; `random<k>` = random control; `old_style` = the old team's construction). |",
             "| `layer` | Decoder layer whose output the vector was added to (-1 for the baseline). |",
             "| `alpha` | Strength: the vector was multiplied by alpha (0 for the baseline). |",
             "| `paper_id`, `citation_bin`, `split` | The paper and the split group it belongs to (tune / test / already_right). |",
             "| `generated_text` | The model's answer under this setting (greedy, same prompt as the filter stage). |",
             "| `m`, `h`, `u`, `hr2`, `hr4`, `hr5`, `perfect`, `n_names` | The shared score of that answer (matched / hallucinated / unretrieved names, rates, exact list). |",
             "| `logp_true_total`, `logp_true_mean` | Log-probability of the TRUE list as the answer, under the same steering (teacher forcing). |",
             "", f"### Columns of `{COMPARISON_FILE}` and `{BINS_FILE}`", "", "| Column | Meaning |", "|--------|---------|",
             "| `vector`, `layer`, `alpha` (, `citation_bin`) | The setting. |",
             "| `n` | Papers. |", "| `open_perfect_%` | % of papers with the exact list. |",
             "| `mean_hr2`, `mean_hr4`, `mean_hr5`, `mean_m`, `mean_h`, `mean_n_names` | Means of the score columns. |",
             "| `mean_logp_true` | Mean log p(true list). |",
             "| `d_perfect_%`, `d_hr2`, `d_logp_true` | Change against the baseline (negative `d_hr2` = fewer errors). |",
             "", "## Comparison (top 15 by HR2 change)", "", "```", comp.head(15).round(3).to_string(index=False), "```"]
    (run_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_scores(run_dir: str | Path) -> pd.DataFrame:
    """layer_scores.csv of a score-only run: per (vector, layer, alpha), the change of log p(true list)
    against the baseline of the SAME papers (paired), and the share of papers whose score went up.
    Sorted by d_logp_true (largest gain first)."""
    run_dir = Path(run_dir)
    df = pd.read_json(run_dir / SCORES_FILE, lines=True, dtype={"paper_id": str})
    if df.empty:
        return df
    base = df[df["vector"] == BASELINE].set_index("paper_id")["logp_true_total"]
    steered = df[df["vector"] != BASELINE].copy()
    steered["d"] = steered["logp_true_total"] - steered["paper_id"].map(base)
    rows = [{"vector": BASELINE, "layer": -1, "alpha": 0.0, "n": int(base.size), "mean_logp_true": base.mean(),
             "d_logp_true": 0.0, "share_improved": 0.0}] if base.size else []
    for (name, layer, alpha), g in steered.groupby(["vector", "layer", "alpha"], sort=True):
        g = g.dropna(subset=["d"])
        rows.append({"vector": name, "layer": int(layer), "alpha": float(alpha), "n": len(g),
                     "mean_logp_true": g["logp_true_total"].mean(), "d_logp_true": g["d"].mean(),
                     "share_improved": float((g["d"] > 0).mean()) if len(g) else float("nan")})
    table = pd.DataFrame(rows, columns=list(LAYER_COLUMNS)).sort_values(["d_logp_true", "vector", "layer"], ascending=[False, True, True])
    table.round(4).to_csv(run_dir / LAYER_FILE, index=False)

    best = table[table["vector"] != BASELINE].head(1)
    one_line = (f"best: {best.iloc[0]['vector']} L{int(best.iloc[0]['layer'])} a{best.iloc[0]['alpha']:g} -> "
                f"log p(true) {best.iloc[0]['d_logp_true']:+.2f}, up for {100 * best.iloc[0]['share_improved']:.0f}% of papers"
                if len(best) else "no steered settings yet")
    card = runs.write_run_card(run_dir, n_papers=int(df["paper_id"].nunique()), n_settings=int(table.shape[0]),
                               status="complete", one_line_result=one_line,
                               result_sentences=[f"Layer screen (score only, no answers generated): {one_line}."])
    lines = [f"# Run `{card['run_id']}` -- Step 3: layer screen (score only)", "",
             "Written by the code (`elm.stages.steer.report`). No answer was generated: for every (vector, layer, alpha)",
             "and paper, only the log-probability of the TRUE author list under steering was computed (teacher forcing).", "",
             f"Result: {one_line}.", "", "| File | One line / row is |", "|------|-------------------|",
             f"| `{SCORES_FILE}` | one paper scored under one setting |",
             f"| `{LAYER_FILE}` | one setting over all papers: `d_logp_true` = mean change against the same papers' baseline, "
             "`share_improved` = share of papers whose score went up; sorted by `d_logp_true` (largest gain first) |", "",
             "Compare a vector with the random control at the same layer and alpha before trusting a gain.", "",
             "## Top 20", "", "```", table.head(20).round(3).to_string(index=False), "```"]
    (run_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table
