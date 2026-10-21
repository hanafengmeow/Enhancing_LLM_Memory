"""What an E6 run's README says (recall_states/report.py): the counts and the names left out (repeat, split_half), the
lens check, the subsets and why pos2plus, per subset the best layer of each reading at each position with its
training-fold and shuffled-label AUCs, every maximum next to its shuffled-label null, the baselines, the best heads,
the code changes accepted, and every column of every file from the stage README; the names table written again."""

import math

import pandas as pd

from elm.stages.analysis.recall_states import report
from elm.stages.analysis.recall_states.measure import READ_AT
from elm.stages.analysis.recall_states.probe import FEATURE_SETS, HIDDEN
from elm.stages.analysis.recall_states.tables import BASELINES, NOT_RETOKENISED, POS2PLUS, SINGLE_HEAD, SUBSETS
from elm.stages.analysis.results import (ALL, AUC, BASELINES as BASE, COLUMNS, E6_AUC_COLUMNS, E6_BASELINE_COLUMNS,
                                         E6_HEAD_COLUMNS, E6_MAXIMA_COLUMNS, E6_NAME_COLUMNS, HEADS, MAXIMA, NAMES, entry_file)

SETTINGS = {"filter_run": "filter/f", "split_tag": "v3", "parts": ["build"], "groups": ["known"], "limit": 5, "n_folds": 3, "seed": 0,
            "probe_l2": 1.0, "probe_iters": 10, "n_common_surnames": 200, "n_label_shuffles": 2}
COUNTS = {"n_papers": 3, "n_mixed": 3, "n_papers_asked": 8, "n_true": 3, "n_made_up": 4, "n_repeat": 2, "n_split_half": 1, "n_weak": 0,
          "n_not_in_text": 1, "n_unlabelled": 0, "n_no_token": 2, "n_fallback": 0, "n_retokenised": 1, "n_papers_no_title": 0,
          "n_lens_not_top1": 1, "n_lens_not_top1_by_kind": {"true": 0, "made-up": 1, "repeat": 0, "split_half": 0},
          "n_lens_not_top1_retokenised": 1, "n_layers": 3, "n_heads": 2, "d_model": 32, "common_surname_min_count": 7,
          "n_by_subset": {ALL: {"n_names": 7, "n_true": 3, "n_made_up": 4, "n_papers": 3},
                          POS2PLUS: {"n_names": 4, "n_true": 1, "n_made_up": 3, "n_papers": 3},
                          NOT_RETOKENISED: {"n_names": 5, "n_true": 2, "n_made_up": 3, "n_papers": 2}}}


def _tables():
    auc = pd.DataFrame([{"subset": s, "read_at": r, "layer": L, "feature_set": fs, "n_features": 4,
                         "auc_mean": 0.5 + 0.1 * L * (fs == HIDDEN) - 0.05 * (s == POS2PLUS), "auc_sd": 0.02 if L else math.nan,
                         "auc_train_mean": 0.9, "auc_shuffled": 0.52 if (fs == HIDDEN and L == 2 and r == "before" and s != NOT_RETOKENISED) else math.nan,
                         "n_folds": 3, "n_folds_scored": 3}
                        for s in SUBSETS for r in READ_AT for L in range(3) for fs in FEATURE_SETS if fs in FEATURE_SETS[:2] or r == "before"],
                       columns=list(E6_AUC_COLUMNS))
    heads = pd.DataFrame([{"subset": s, "rank": 1, "read_at": "before", "layer": 2, "head": 1, "auc_mean": 0.9, "auc_sd": 0.01,
                           "n_folds_scored": 3, "true_mean": 0.3, "made_up_mean": 0.1} for s in SUBSETS], columns=list(E6_HEAD_COLUMNS))
    base = pd.DataFrame([{"subset": s, "feature": f, "n_features": 1, "auc_mean": 0.55, "auc_sd": 0.1, "auc_train_mean": 0.56, "n_folds": 3,
                          "n_folds_scored": 3, "true_mean": 1.0, "made_up_mean": 2.0} for s in SUBSETS for f in BASELINES],
                        columns=list(E6_BASELINE_COLUMNS))
    maxima = pd.DataFrame([{"subset": ALL, "feature_set": HIDDEN, "read_at": "before", "n_candidates": 3, "best_layer": 2, "best_head": math.nan,
                            "auc_max": 0.7, "n_shuffles": 2, "shuffled_max_mean": 0.6, "shuffled_max_max": 0.62, "n_shuffled_at_or_above": 0,
                            "p_max": 1 / 3},
                           {"subset": ALL, "feature_set": SINGLE_HEAD, "read_at": "any", "n_candidates": 18, "best_layer": 2, "best_head": 1,
                            "auc_max": 0.9, "n_shuffles": 2, "shuffled_max_mean": 0.595, "shuffled_max_max": 0.61, "n_shuffled_at_or_above": 0,
                            "p_max": 1 / 3},
                           {"subset": NOT_RETOKENISED, "feature_set": HIDDEN, "read_at": "before", "n_candidates": 3, "best_layer": 2,
                            "best_head": math.nan, "auc_max": 0.7, "n_shuffles": 0, "shuffled_max_mean": math.nan, "shuffled_max_max": math.nan,
                            "n_shuffled_at_or_above": 0, "p_max": math.nan}], columns=list(E6_MAXIMA_COLUMNS))
    names = pd.DataFrame(columns=list(E6_NAME_COLUMNS))
    e6 = pd.DataFrame([dict.fromkeys(COLUMNS["E6"], 0)])
    return {entry_file("E6"): e6, entry_file("E6", NAMES): names, entry_file("E6", AUC): auc, entry_file("E6", HEADS): heads,
            entry_file("E6", BASE): base, entry_file("E6", MAXIMA): maxima}


def test_best_layer_and_the_readme():
    tables = _tables()
    auc = tables[entry_file("E6", AUC)]
    assert report._best(auc, HIDDEN, "before") == "0.70 (sd 0.02; train 0.90; shuffled 0.52) at layer 2"
    assert report._best(auc, HIDDEN, "last") == "0.70 (sd 0.02; train 0.90) at layer 2"           # no shuffled value there
    assert report._best(auc, HIDDEN) == "0.70 (sd 0.02; train 0.90; shuffled 0.52) at layer 2 (before)"
    assert report._best(auc, HIDDEN, "before", POS2PLUS) == "0.65 (sd 0.02; train 0.90; shuffled 0.52) at layer 2"
    assert report._best(auc[auc["layer"] == 0], HIDDEN, "last") == "0.50 (train 0.90) at layer 0"   # no sd with one fold
    assert report._best(auc.iloc[:0], HIDDEN) == "none"
    card = {"run_id": "r", "one_line_result": "E6: ...", "settings": SETTINGS}
    text = report.recall_states_readme(card, tables, COUNTS)
    assert "### Subset `all`" in text and "### Subset `pos2plus`" in text and "### Subset `not_retokenised`" in text
    assert "| hidden | 0.70 (sd 0.02; train 0.90; shuffled 0.52) at layer 2 | 0.70 (sd 0.02; train 0.90) at layer 2 | 0.70 (sd 0.02; train 0.90) at layer 2 |" in text
    assert "| hidden | 0.65 (sd 0.02; train 0.90; shuffled 0.52) at layer 2 |" in text            # pos2plus
    assert "| lens_logp | 0.50 (train 0.90) at layer 0 | none | none |" in text                 # the lens: before only
    assert "selected over every layer (3) with 3-fold cross-validation" in text
    # the subsets and why
    assert "- `pos2plus`: the names at list position 2 or later: the first name's \"before\" token is always the prompt's last token" in text
    assert "1 true and 3 made-up names of 3 papers; its maxima get the shuffled-label null." in text
    assert "2 true and 3 made-up names of 2 papers; no shuffled-label null (real tables only)." in text
    # the null of each maximum
    assert "## The null of each maximum" in text and "cannot give less than 0.33" in text
    assert "| all | hidden | before | 3 | 0.700 (layer 2) | 0.600 / 0.620 | 0 of 2 | 0.333 |" in text
    assert "| all | head | any | 18 | 0.900 (layer 2, head 1) | 0.595 / 0.610 | 0 of 2 | 0.333 |" in text
    assert "| not_retokenised | hidden | before | 3 | 0.700 (layer 2) | no null | - of 0 | - |" in text
    # the counts, the names left out, the lens check
    assert "2 `repeat`" in text and "1 `split_half`" in text and "0 the panel labelled neither way" in text
    assert "Lens check: 1 names whose first token is not the top-1 token" in text and "made-up 1" in text and "1 in retokenised rows" in text
    assert "## Baselines to beat" in text and "entropy_last_layer" in text and "limit 5 papers" in text
    assert "3 true, 4 made-up" in text and "count >= 7" in text and "`e6_hidden.pt`" in text and "bfloat16" in text
    assert "1 not found in the text" in text and "2 with no token" in text and "1 answers whose token count is not the filter run's" in text
    assert "2 label shuffles" in text and "about 41 MB" in text and "counted over the other papers" in text
    assert "## Code changes accepted" not in text and "counts_recovered" not in text
    for name in tables:
        assert f"`{name}`:" in text
    assert "| `auc_mean`, `auc_sd` |" in text and "| `surname`, `surname_count` |" in text   # columns sharing a meaning share a row
    assert "| `auc_shuffled` |" in text and "| `span_kind` |" in text and "| `retokenised` |" in text and "| `panel_kind` |" in text
    assert "| `subset` |" in text and "| `p_max` |" not in text and "| `n_shuffled_at_or_above`, `p_max` |" in text
    assert "(not in the stage README)" not in text


def test_the_readme_states_a_missing_null_recovered_counts_and_accepted_code_changes():
    tables = _tables()
    tables[entry_file("E6", MAXIMA)] = tables[entry_file("E6", MAXIMA)].assign(n_shuffles=0, p_max=math.nan)
    card = {"run_id": "r", "one_line_result": "E6: ...", "settings": {**SETTINGS, "n_label_shuffles": 0},
            "code_changes_accepted": [{"from": "a" * 40, "to": "b" * 40, "files": ["src/elm/x.py"], "reason": "only the tail", "date": "2026-10-21"}]}
    text = report.recall_states_readme(card, tables, {**COUNTS, "counts_recovered": 1})
    assert "No shuffle was run (n_label_shuffles 0): the maxima have no null." in text
    assert "computed again from the answers and the names table (`counts_recovered`)" in text
    assert "## Code changes accepted" in text and "reason: only the tail" in text


def test_the_run_files_and_the_names_table_written_again(tmp_dir):
    """write_recall_states_run writes every table (the names table again, atomically: the CPU part's labels), the card
    (complete, the counts under checks.E6) and the README."""
    tables = _tables()
    names = pd.DataFrame([dict.fromkeys(E6_NAME_COLUMNS, 0)])
    (tmp_dir / entry_file("E6", NAMES)).write_text("old,table\n1,2\n")
    tables[entry_file("E6", NAMES)] = names
    card = report.write_recall_states_run(tmp_dir, tables, COUNTS, SETTINGS, "qwen3-32b", ["filter/f"], {})
    assert list(pd.read_csv(tmp_dir / entry_file("E6", NAMES)).columns) == list(E6_NAME_COLUMNS)
    assert card["status"] == "complete" and card["checks"]["E6"]["n_repeat"] == 2
    assert "2 repeat, 1 split_half left out" in card["one_line_result"] and "at list position >= 2 0.65" in card["one_line_result"]
    assert not list(tmp_dir.glob(".*.tmp")) and (tmp_dir / "README.md").exists() and (tmp_dir / entry_file("E6", MAXIMA)).exists()
