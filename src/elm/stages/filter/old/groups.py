"""Scoring an old-path filter run: per-paper groups and the per-bin table (pandas only, no model).

Reads a run folder's ``mc_results.jsonl`` and ``open_results.jsonl`` and joins
them with the prepared paper list.

Paper groups:
  knows               = MC random_field right in EVERY shuffle (filter.knows_rule: all_correct, the one rule here)
  cant_say            = HR2 > label.recall_failure_threshold (the one threshold, shared with the label stage)
  knows_but_cant_say  = knows and cant_say      <- the papers we want to steer
  knows_and_says      = knows and not cant_say
  does_not_know       = not knows
Extra flags: knows_strict (knows, and the no-title control was NOT right both
times), knows_hard (collaborator_swap right both times), group_strict.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ....authorship.distractors import COLLABORATOR_SWAP, RANDOM_FIELD, SAME_FIELD_SWAP
from ....authorship.papers import bins_in_order, load_candidate_papers
from ....authorship.questions.mc4_no_title import MODE as NO_TITLE
from ....common.config import ConfigError, load_config
from ....common.files import read_jsonl
from ..results import DOES_NOT_KNOW, KNOWS_AND_SAYS, KNOWS_BUT_CANT_SAY, MC_FILE, NOT_MEASURED, OPEN_FILE

# short tag used in column names -> mode
MODE_TAGS = {"v1": RANDOM_FIELD, "v2": SAME_FIELD_SWAP, "no_title": NO_TITLE, "collab": COLLABORATOR_SWAP}
KNOWS_RULE = "all_correct"   # the one value of base.yaml filter.knows_rule this module applies; another is refused


def paper_groups(out_dir: str | Path) -> pd.DataFrame:
    """One row per paper with its MC results, open-question score and groups.

    A paper needs the random_field MC (every shuffle) and the open answer to
    be listed. The other MC modes are optional: their columns are empty (NaN)
    when the mode was not run for that paper.

    Flags
      knows         random_field right in every shuffle
      knows_strict  knows AND the no-title control NOT right in every shuffle
                    (the title was needed, so it is not a surface-cue guess)
      knows_hard    collaborator_swap right in every shuffle
      cant_say      HR2 > threshold
    ``group`` uses ``knows``; ``group_strict`` uses ``knows_strict``
    (NOT_MEASURED when the no-title control was not run).
    """
    cfg = load_config()
    n_shuffles = int(cfg["filter"]["n_shuffles"])
    if cfg["filter"]["knows_rule"] != KNOWS_RULE:
        raise ConfigError(f"base.yaml filter.knows_rule is {cfg['filter']['knows_rule']!r}: the old path applies only "
                          f"{KNOWS_RULE!r} (knows = random_field right in every shuffle)")
    thr = float(cfg["label"]["recall_failure_threshold"])
    out_dir = Path(out_dir)

    mc = pd.DataFrame(read_jsonl(out_dir / MC_FILE))
    op = pd.DataFrame(read_jsonl(out_dir / OPEN_FILE))
    if mc.empty or op.empty or "mode" not in mc.columns:     # no rows, or a measure run (kinds, not modes)
        return pd.DataFrame()
    cand = pd.DataFrame(load_candidate_papers())             # papers_9108.csv through its owner, authorship/papers.py
    cand["n_authors"] = cand["authors"].map(len)             # the file's n_authors column: written as len(authors)

    per = (mc.groupby(["paper_id", "mode"])["correct"]
             .agg(acc="mean", all_correct="min", n="size").reset_index())
    df = cand[["paper_id", "title", "year", "field", "citations", "citation_bin", "n_authors"]]
    for tag, mode in MODE_TAGS.items():
        sub = per[(per["mode"] == mode) & (per["n"] >= n_shuffles)]
        sub = sub.rename(columns={"acc": f"mc_{tag}_acc", "all_correct": f"mc_{tag}_all_correct"})
        df = df.merge(sub[["paper_id", f"mc_{tag}_acc", f"mc_{tag}_all_correct"]],
                      on="paper_id", how="inner" if mode == RANDOM_FIELD else "left")
    open_cols = ["paper_id", "generated_text", "m", "h", "u", "hr2", "hr4", "hr5", "perfect", "n_names"]
    df = df.merge(op[open_cols].drop_duplicates("paper_id"), on="paper_id", how="inner")

    df["knows"] = df["mc_v1_all_correct"].astype(int) == 1
    df["cant_say"] = df["hr2"] > thr
    df["group"] = DOES_NOT_KNOW
    df.loc[df["knows"] & df["cant_say"], "group"] = KNOWS_BUT_CANT_SAY
    df.loc[df["knows"] & ~df["cant_say"], "group"] = KNOWS_AND_SAYS

    # Stricter and harder versions of "knows" (empty when the mode is missing).
    has_nt = df["mc_no_title_all_correct"].notna()
    has_cb = df["mc_collab_all_correct"].notna()
    strict = df["knows"] & (df["mc_no_title_all_correct"] != 1)
    df["knows_strict"] = strict.astype("boolean").where(has_nt, pd.NA)
    df["knows_hard"] = (df["mc_collab_all_correct"] == 1).astype("boolean").where(has_cb, pd.NA)
    df["group_strict"] = DOES_NOT_KNOW
    df.loc[strict & df["cant_say"], "group_strict"] = KNOWS_BUT_CANT_SAY
    df.loc[strict & ~df["cant_say"], "group_strict"] = KNOWS_AND_SAYS
    df.loc[~has_nt, "group_strict"] = NOT_MEASURED
    return df


def bin_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-citation-bin summary (plus an 'all' row), in config bin order."""
    bins = bins_in_order(df["citation_bin"])
    rows = []
    for b in bins + ["all"]:
        g = df if b == "all" else df[df["citation_bin"] == b]
        rows.append({
            "bin": b,
            "n": len(g),
            "mc_v1_acc": g["mc_v1_acc"].mean(),
            "mc_v1_both_right_%": 100 * g["mc_v1_all_correct"].mean(),
            "mc_v2_both_right_%": 100 * g["mc_v2_all_correct"].mean(),
            "mc_no_title_both_right_%": 100 * g["mc_no_title_all_correct"].mean(),
            "mc_collab_both_right_%": 100 * g["mc_collab_all_correct"].mean(),
            "n_collab": int(g["mc_collab_all_correct"].notna().sum()),   # papers that have the collab mode
            "open_perfect_%": 100 * g["perfect"].mean(),
            "mean_hr2": g["hr2"].mean(),
            "n_knows_but_cant_say": int((g["group"] == KNOWS_BUT_CANT_SAY).sum()),
            "n_kbcs_strict": int((g["group_strict"] == KNOWS_BUT_CANT_SAY).sum()),
            "n_knows_hard": int((g["knows_hard"] == True).sum()),  # noqa: E712 (nullable column)
        })
    return pd.DataFrame(rows).set_index("bin")


def verdict(df: pd.DataFrame, column: str = "group") -> str:
    """One line with the split of the papers by ``column`` ("group" or
    "group_strict"). It only reports the counts; whether a model has "enough"
    knows-but-can't-say papers is for us to decide when comparing models."""
    n = len(df)
    parts = []
    for g in (KNOWS_BUT_CANT_SAY, KNOWS_AND_SAYS, DOES_NOT_KNOW, NOT_MEASURED):
        k = int((df[column] == g).sum())
        if g == NOT_MEASURED and k == 0:
            continue
        parts.append(f"{g} {k} ({100 * k / n:.1f}%)" if n else f"{g} 0")
    return f"{n} papers: " + " | ".join(parts)
