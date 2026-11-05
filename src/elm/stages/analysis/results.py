"""What an analysis run leaves (data/runs/analysis/<date>_<model>_<tag>/): the entry ids of the analysis plan
(docs/discussions/analysis/README.md), the file of each entry and its columns, and the loaders. Every column is
explained in the Metrics table of README.md next to this file (tests/test_architecture.py checks it)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common.runs import resolve_run
from ..label.results import KNOWN, NOTSURE, RECALLED, TIGHT, UNKNOWN, old_column_names, with_new_group_names

STAGE = "analysis"

# The entries of the plan, in its order. A: what the model holds but cannot say; B: what it writes when it does not
# know; C: data quality of Step 1; D: recognition (the multiple choice) and the groups; E: the steering vectors (E1-E3
# are steering results concluded by hand; E4 reads finished vectors runs; E5 reads the shards of a steer run that is
# still being written, a run of its own: steer_partial.py; E6 loads the model and reads its states at the names of
# its own answers, a run of its own: recall_states/; E7 reads the per-paper differences of a vectors run and the
# states of a finished E6 run: direction_cosines.py).
ENTRIES = ("A1", "A2", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "D1", "D2", "D3", "D4", "E4", "E5", "E6", "E7")
STEER_ENTRIES = ("E5",)                                        # the entries that read a steer run, not a filter run
MODEL_ENTRIES = ("E6",)                                        # the entries that load the model (a GPU run of its own)
VECTORS_ENTRIES = ("E4", "E7")                                 # the entries that read vectors runs (``vectors_runs``)
FILTER_ENTRIES = tuple(e for e in ENTRIES if e not in STEER_ENTRIES and e not in MODEL_ENTRIES)
EXAMPLE_ENTRIES = tuple(e for e in ENTRIES if e[0] in "ABD")   # the entries whose raw answers examples.md shows
EXAMPLES_FILE = "examples.md"
ALL = "all"            # the bin value of the row over every paper (the last row of a per-bin table); E5: the group of every paper
OTHER = "other"        # C1: a paper whose team size is in no bin of base.yaml analysis.team_sizes
NONE_LETTER = "none"   # D2: an order whose stored ``chosen`` is empty (no letter found)


def entry_file(entry: str, part: str | None = None) -> str:
    """``a1.csv`` for entry A1; ``b4_positions.csv`` for its second table ``part``."""
    return f"{entry.lower()}{'_' + part if part else ''}.csv"


POSITIONS = "positions"   # the second table of B4
SETTINGS, CONTROLS = "settings", "controls"   # E5's tables next to e5.csv (the cells): every finished setting, the controls per layer
# E6's tables next to e6.csv (the counts): recall_states/
NAMES, AUC, HEADS, BASELINES, MAXIMA = "names", "auc", "heads", "baselines", "maxima"
RECALL = "recall"         # E7's second table, e7_recall.csv (the E6 states against the vectors), next to e7.csv (the bins)
# The subsets of E4 (column ``subset``): the known tune papers, and the unknown ones split by consistent_wrong (the same
# false team chosen in >= 3 orders). A run before 2026-10-18 wrote target / control_same_false_team / control_other.
E4_SUBSETS = (KNOWN, f"{UNKNOWN}_same_false_team", f"{UNKNOWN}_other")
D4_OTHER_GROUPS = (UNKNOWN, RECALLED, NOTSURE)   # the columns n_<group> of d4.csv after the known group's, in this order

# The columns of each file (WRITTEN_COLUMNS; defined in README.md -> Metrics).
PER_BIN = ("bin", "n")
COLUMNS = {
    "A1": (*PER_BIN, "named_share", "r0_share", "r1_share", "r2_share", "mean_m", "mean_h", "mean_u", "mean_info",
           "mean_truth"),
    "A2": (*PER_BIN, "same_level_share", "identical_text_share",
           *(f"n_{a}_{b}" for a in ("R0", "R1", "R2") for b in ("R0", "R1", "R2"))),
    "B1": (*PER_BIN, "clean_list_share", "preamble_share", "refusal_share", "empty_share", "cut_off_share",
           "mean_n_names", "mean_n_names_listed"),
    "B2": ("rank", "name", "n_papers", "n_mentions", "n_bins", "first_paper_id"),
    "B3": (*PER_BIN, "n_with_made_up", "n_near_miss_papers", "near_miss_share", "n_made_up_names",
           "n_near_miss_names", "near_miss_name_share"),
    "B4": (*PER_BIN, "n_with_names", "fa1_share", "first_is_any_true_share", "first_author_anywhere_share",
           "n_matched", "mean_model_position", "mean_true_position", "matched_at_model_pos1_share"),
    "C1": ("team_size", "n", "n_cut", "cut_share", "mean_n_tokens", "mean_n_names", "mean_info"),
    "C2": (*PER_BIN, "n_stop", "stop_share", "n_length", "length_share", "n_other"),
    "C3": (*PER_BIN, "n_changed", "changed_share", "n_level_changed", "level_changed_share", "n_flag_mismatch"),
    "D1": (*PER_BIN, "n_complete", "n_pass", "pass_share", "n_strong", "strong_share", "mean_a", "mean_p_true",
           "pass_share_tight"),
    "D2": ("kind", "letter", "n_orders", "n_chosen", "chosen_share", "mean_prob", "n_true_here", "accuracy_true_here"),
    "D3": ("bin", "n_second_draw", "n_compared", "n_both", "n_one", "n_neither", "pass_agree_rate", "pass_kappa",
           "strong_both_share"),
    "E4": ("vectors_run", "vector", "kind", "layer", "subset", "n", "separation", "ci_low", "ci_high", "mean_projection"),
    "E5": ("run", "group", "metric", "position", "strength", "layer", "alpha", "setting_id", "method", "aggregation", "n", "effect",
           "ci_low", "ci_high", "rank_in_cell", "n_controls_in_cell", "p_cell", "rank_pooled", "n_controls_pooled", "pooled_layers",
           "p_pooled"),
    "D4": (*PER_BIN, f"n_{KNOWN}", f"{KNOWN}_share", f"n_{KNOWN}_r0", f"n_{KNOWN}_r1", *(f"n_{g}" for g in D4_OTHER_GROUPS),
           f"n_{KNOWN}{TIGHT}", f"{KNOWN}_share{TIGHT}"),
    "E6": ("n_papers", "n_names", "n_true", "n_made_up", "n_repeat", "n_split_half", "n_weak", "n_not_in_text", "n_unlabelled",
           "n_no_token", "n_fallback", "n_retokenised", "n_papers_no_title", "n_lens_not_top1", "n_layers", "n_heads", "d_model"),
    "E7": ("vectors_run", "diffs_run", "subset_kind", "subset", "n", "n_papers", "layer", "cosine_leave_out", "cosine_all",
           "null_mean", "null_low", "null_high", "n_null"),
}
# E7 (direction_cosines.py): per subset of the E6 names, read position, layer and real vector, the cosine of the
# true-minus-made-up direction with the vector and its within-paper shuffled null.
E7_RECALL_COLUMNS = ("recall_states_run", "vectors_run", "vector", "subset", "read_at", "layer", "n_true", "n_made_up", "cosine",
                     "null_mean", "null_low", "null_high", "n_null", "direction_norm", "natural_norm")
POSITION_COLUMNS = ("model_position", "true_position", "n_pairs")
# E5 (steer_partial.py; one or several steer runs, each row names its ``run``): every finished setting with the interval of
# its effect, and the ``<cell>:controls`` conditions (kind controls); the controls per cell.
E5_SETTING_COLUMNS = ("run", "group", "metric", "setting_id", "kind", "method", "aggregation", "seed", "layer", "alpha", "strength",
                      "position", "sign", "n", "mean", "effect", "ci_low", "ci_high")
E5_CONTROL_COLUMNS = ("run", "group", "metric", "position", "strength", "layer", "alpha", "n_controls", "control_mean", "control_sd",
                      "control_min", "control_max", "random_mean", "shuffled_mean")
LAYER_CURVES = (("m", KNOWN), ("hr2", KNOWN), ("info", KNOWN), ("m", RECALLED))   # the layer-curves figures of an E5 run (figures.py): metric, group; hr2 only when the look measured it
# E6 (recall_states/): one row per name of a mixed answer, the probes' AUC per subset of names, position, layer and
# feature set, every attention head's AUC, the three baselines, and each maximum next to its shuffled-label null. A table
# written by the GPU part of 2026-10-21 (commit 57634c2) has no ``panel_kind``: measure.load_states adds it.
E6_NAME_COLUMNS = ("paper_id", "citation_bin", "group", "name_index", "position", "n_names", "name", "kind", "panel_kind",
                   "true_author", "surname", "surname_count", "first_author_full_name", "char_start", "char_end", "span_kind",
                   "token_start", "token_end", "n_name_tokens", "before_token", "first_token", "first_token_id", "n_prompt_tokens",
                   "n_answer_tokens", "title_token_start", "title_token_end", "fallback", "retokenised")
E6_AUC_COLUMNS = ("subset", "read_at", "layer", "feature_set", "n_features", "auc_mean", "auc_sd", "auc_train_mean", "auc_shuffled",
                  "n_folds", "n_folds_scored")
E6_HEAD_COLUMNS = ("subset", "rank", "read_at", "layer", "head", "auc_mean", "auc_sd", "n_folds_scored", "true_mean", "made_up_mean")
E6_BASELINE_COLUMNS = ("subset", "feature", "n_features", "auc_mean", "auc_sd", "auc_train_mean", "n_folds", "n_folds_scored",
                       "true_mean", "made_up_mean")
E6_MAXIMA_COLUMNS = ("subset", "feature_set", "read_at", "n_candidates", "best_layer", "best_head", "auc_max", "n_shuffles",
                     "shuffled_max_mean", "shuffled_max_max", "n_shuffled_at_or_above", "p_max")
WRITTEN_COLUMNS = {**{entry_file(e): cols for e, cols in COLUMNS.items()},
                   entry_file("B4", POSITIONS): POSITION_COLUMNS, entry_file("E5", SETTINGS): E5_SETTING_COLUMNS,
                   entry_file("E5", CONTROLS): E5_CONTROL_COLUMNS, entry_file("E6", NAMES): E6_NAME_COLUMNS,
                   entry_file("E6", AUC): E6_AUC_COLUMNS, entry_file("E6", HEADS): E6_HEAD_COLUMNS,
                   entry_file("E6", BASELINES): E6_BASELINE_COLUMNS, entry_file("E6", MAXIMA): E6_MAXIMA_COLUMNS,
                   entry_file("E7", RECALL): E7_RECALL_COLUMNS}


E7_FIGURES = {"bins": "direction_cosines_bins.png", "recall": "direction_cosines_recall.png"}   # an E7 run's figures (figures.py), from e7.csv and e7_recall.csv


def layer_curves_name(metric: str, group: str) -> str:
    """``layer_curves_<metric>_<group>.png``: the effect of every real vector and of the controls by layer, one panel per
    strength, in an E5 run's figures folder (common/plots.FIGURES_DIR)."""
    return f"layer_curves_{metric}_{group}.png"


def load_entry(run: str | Path, entry: str, part: str | None = None) -> pd.DataFrame | None:
    """The table of one entry (``part``: its second table, e.g. POSITIONS of B4) of an analysis run (a reference
    such as ``analysis/<run id>``, or its folder); None when the run skipped the entry (run.json -> skipped says why).
    A run before 2026-10-18 is read with today's group names (label/results.OLD_GROUP_NAMES): D4's ``n_target`` ->
    ``n_known``, E4's subset ``control_other`` -> ``unknown_other``."""
    f = resolve_run(run) / entry_file(entry, part)
    if not f.exists():
        return None
    df = with_new_group_names(pd.read_csv(f, dtype={"bin": str, "first_paper_id": str, "pooled_layers": str}), COLUMNS.get(entry, ()) if not part else ())
    if entry == "E4" and "subset" in df.columns:
        old = old_column_names(E4_SUBSETS)
        df["subset"] = df["subset"].map(lambda v: old.get(v, v))
    return df
