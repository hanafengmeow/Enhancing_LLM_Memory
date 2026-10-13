"""Writing a gap run's summary: bin_table.csv, run.json (which also rebuilds data/INDEX.md) and README.md."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs
from ...common.config import load_config
from .results import BINS_FILE, RESULTS_FILE


def summarize_gap(run_dir: str | Path) -> pd.DataFrame:
    """Means per citation bin (plus an 'all' row) -> bin_table.csv; then the run card and README."""
    run_dir = Path(run_dir)
    df = pd.read_json(run_dir / RESULTS_FILE, lines=True, dtype={"paper_id": str})
    if df.empty:
        return df
    bins = [b for b in load_config()["prepare"]["bins"] if b in set(df["citation_bin"])]
    rows = []
    for b in bins + ["all"]:
        g = df if b == "all" else df[df["citation_bin"] == b]
        rows.append({"bin": b, "n": len(g),
                     "logp_true_total": g["logp_true_total"].mean(), "logp_true_mean": g["logp_true_mean"].mean(),
                     "logp_own_total": g["logp_own_total"].mean(), "logp_own_mean": g["logp_own_mean"].mean(),
                     "margin": g["margin"].mean(), "frac_true_more_likely": (g["margin"] > 0).mean()})
    table = pd.DataFrame(rows).set_index("bin")
    table.round(4).to_csv(run_dir / BINS_FILE)
    a = table.loc["all"]
    one_line = (f"{len(df)} papers; mean log p(true list) {a['logp_true_total']:.1f} vs own answer {a['logp_own_total']:.1f}; "
                f"true list more likely than own answer for {100 * a['frac_true_more_likely']:.0f}%")
    card = runs.write_run_card(run_dir, n_papers=len(df), status="complete", one_line_result=one_line,
                               result_sentences=[
                                   f"The true author list has mean log-probability {a['logp_true_total']:.1f} in total "
                                   f"({a['logp_true_mean']:.2f} per token) under the model.",
                                   f"The model's own filter-stage answer has {a['logp_own_total']:.1f} in total ({a['logp_own_mean']:.2f} per token).",
                                   f"The true list is more likely than the model's own answer for {100 * a['frac_true_more_likely']:.0f}% of the papers; "
                                   f"the mean margin is {a['margin']:.1f}."])
    _write_readme(run_dir, card, table)
    return table


def _write_readme(run_dir: Path, card: dict, table: pd.DataFrame) -> None:
    lines = [f"# Run `{card['run_id']}` -- Step 1.5 (gap): log-probability of the true author list", "",
             "Written by the code (`elm.stages.gap.report`). Settings are in `run.json`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             "## Files", "",
             "| File | One line / row is |", "|------|-------------------|",
             f"| `{RESULTS_FILE}` | one paper |", f"| `{BINS_FILE}` | one citation bin (last row `all`) |", "",
             f"### Columns of `{RESULTS_FILE}`", "",
             "| Key | Meaning |", "|-----|---------|",
             "| `paper_id`, `citation_bin` | The paper. |",
             "| `logp_true_total` | Sum of log p(token) over the tokens of the TRUE author list (`Name; Name; ...`) as the answer to the open question. Higher (closer to 0) = more likely. |",
             "| `logp_true_mean` | The same divided by the number of tokens. |",
             "| `n_tokens_true` | Number of tokens of the true list. |",
             "| `logp_own_total`, `logp_own_mean`, `n_tokens_own` | The same for the model's own filter-stage answer (`generated_text`). Empty if no answer was stored. |",
             "| `margin` | `logp_true_total - logp_own_total`. Usually <= 0 (greedy decoding picks likely tokens); close to 0 = the true list was almost said. |",
             "", f"### Columns of `{BINS_FILE}`", "", "Means of the columns above per citation bin, plus `n` (papers) and `frac_true_more_likely` (share of papers with margin > 0).", "",
             "## Per-bin table", "", "```", table.round(3).to_string(), "```"]
    (run_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
