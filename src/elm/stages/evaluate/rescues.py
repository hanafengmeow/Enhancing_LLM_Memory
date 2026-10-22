"""The rescued and lost papers of every condition (rescues.csv): per setting of a steer run (the real vectors, -v, the
random and shuffled controls; never the baseline), group and variant, how many papers the push rescued (M 0 under the
baseline, above 0 under the setting), how many it lost (M above 0 under the baseline, 0 under the setting), the net
change of M, and the rescued papers counted by the best match level of the names the pushed answer got right
(metrics/README.md: L1 exact ... L4 surname + first initial; the L3.5 swapped-components pairs count in L4, as the
strict match treats them). The levels are read from the stored answer text with the panel's own matcher
(authorship/metrics/panel.answer_matches: the steer run stores the counts, not the pairs), for the rescued rows only.
The user's check of layer 24 on 2026-10-21 (most rescues were surname + initial matches) is what this table makes
routine. Columns: results.py RESCUE_COLUMNS, explained in README.md.
"""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.metrics.panel import answer_matches
from ..steer.results import BASELINE
from .results import MATCH_LEVELS, RESCUE_COLUMNS, RESCUE_LEVEL_COLUMNS
from .tables import with_groups

M, D_M = "m", "d_m"


def best_level(levels: list[float]) -> int | None:
    """The best (lowest) match level of an answer's matched pairs as one of MATCH_LEVELS: 3.5 (the full given name
    with its components swapped) counts as 4, as the strict match treats it (panel.STRICT_THRESHOLD); None without a pair."""
    return int(math.ceil(min(levels))) if levels else None


def _rescued_levels(rescued: pd.DataFrame, answers: dict[str, pd.DataFrame], authors: dict[str, list[str]]) -> pd.Series:
    """The best match level (``best_level``) of the pushed answer of every rescued row: the stored generated_text and
    finish_reason of the row's run, scored again by the panel's matcher against the paper's true authors."""
    texts = {}
    for run, table in answers.items():
        reasons = table["finish_reason"] if "finish_reason" in table else [None] * len(table)
        texts.update({(run, pid, sid): (text, reason if isinstance(reason, str) else None)
                      for pid, sid, text, reason in zip(table["paper_id"], table["setting_id"], table["generated_text"], reasons)})
    cache = {}
    out = []
    for key in zip(rescued["run"], rescued["paper_id"], rescued["setting_id"]):
        if key not in cache:
            if key not in texts:
                raise ValueError(f"rescues: no stored answer for paper {key[1]} under setting {key[2]} of {key[0]}")
            text, reason = texts[key]
            cache[key] = best_level(answer_matches(authors.get(key[1], []), text, reason)["levels"])
        out.append(cache[key])
    return pd.Series(out, index=rescued.index, dtype="float")


def rescues_table(papers: pd.DataFrame, answers: dict[str, pd.DataFrame], authors: dict[str, list[str]], variant: str) -> pd.DataFrame:
    """rescues.csv (RESCUE_COLUMNS) for the per-paper table of tables.paper_table: for every condition but the baseline,
    every group label (as groups.csv: ``<group>:full_name`` shows the levels where L1-L3 were possible) and ``variant``:
    ``n`` papers, ``n_rescued`` (baseline M 0, pushed M above 0), ``n_lost`` (the reverse), ``net_m`` (the sum of
    ``d_m``) and the rescued papers by their best match level, ``rescued_L1`` ... ``rescued_L4`` (their sum is
    ``n_rescued``: a paper with M above 0 has a pair at a level up to 4). ``answers`` = {run reference: its answers}
    (the stored texts the levels are read from), ``authors`` = {paper id: the true authors}."""
    df = with_groups(papers, variant).reset_index(drop=True)
    base = papers[papers["setting_id"] == BASELINE].drop_duplicates(["run", "paper_id"])
    base_m = pd.to_numeric(base[M], errors="coerce")
    base_m.index = pd.MultiIndex.from_arrays([base["run"], base["paper_id"]])
    df = df[df["setting_id"] != BASELINE].copy()
    df["base_m"] = base_m.reindex(pd.MultiIndex.from_arrays([df["run"], df["paper_id"]])).to_numpy()
    df["pushed_m"] = pd.to_numeric(df[M], errors="coerce")
    df["rescued"] = (df["base_m"] == 0) & (df["pushed_m"] > 0)
    df["lost"] = (df["base_m"] > 0) & (df["pushed_m"] == 0)
    df["level"] = math.nan
    if df["rescued"].any():
        df.loc[df["rescued"], "level"] = _rescued_levels(df[df["rescued"]], answers, authors).to_numpy()
    rows = []
    for (run, sid, kind, g), part in df.groupby(["run", "setting_id", "kind", "group_label"], sort=False):
        rec = {"run": run, "setting_id": sid, "kind": kind, "group": g, "variant": variant, "n": len(part),
               "n_rescued": int(part["rescued"].sum()), "n_lost": int(part["lost"].sum()),
               "net_m": float(pd.to_numeric(part[D_M], errors="coerce").sum())}
        rec.update({col: int((part["level"] == level).sum()) for col, level in zip(RESCUE_LEVEL_COLUMNS, MATCH_LEVELS)})
        rows.append(rec)
    return pd.DataFrame(rows, columns=list(RESCUE_COLUMNS))
