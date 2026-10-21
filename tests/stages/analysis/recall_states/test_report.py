"""What an E6 run's README says (recall_states/report.py): the best layer of each reading at each position with its
training-fold and shuffled-label AUCs, the baselines, the best heads next to the shuffled-label null of the best
head, the counts, the code changes accepted, and every column of every file from the stage README."""

import math

import pandas as pd

from elm.stages.analysis.recall_states import report
from elm.stages.analysis.recall_states.measure import READ_AT
from elm.stages.analysis.recall_states.probe import BASELINES, FEATURE_SETS, HIDDEN
from elm.stages.analysis.results import (AUC, BASELINES as BASE, COLUMNS, E6_AUC_COLUMNS, E6_BASELINE_COLUMNS, E6_HEAD_COLUMNS,
                                         E6_NAME_COLUMNS, HEADS, NAMES, entry_file)

SETTINGS = {"filter_run": "filter/f", "split_tag": "v3", "parts": ["build"], "groups": ["known"], "limit": 5, "n_folds": 3, "seed": 0,
            "probe_l2": 1.0, "probe_iters": 10, "n_common_surnames": 200, "n_label_shuffles": 2}
COUNTS = {"n_papers": 3, "n_mixed": 3, "n_papers_asked": 8, "n_true": 3, "n_made_up": 4, "n_weak": 0, "n_not_in_text": 1, "n_no_token": 2,
          "n_fallback": 0, "n_retokenised": 1, "n_papers_no_title": 0, "n_layers": 3, "n_heads": 2, "d_model": 32,
          "common_surname_min_count": 7, "heads_shuffled_max": [0.61, 0.58]}


def _tables():
    auc = pd.DataFrame([{"read_at": r, "layer": L, "feature_set": fs, "n_features": 4, "auc_mean": 0.5 + 0.1 * L * (fs == HIDDEN),
                         "auc_sd": 0.02 if L else math.nan, "auc_train_mean": 0.9,
                         "auc_shuffled": 0.52 if (fs == HIDDEN and L == 2 and r == "before") else math.nan, "n_folds": 3, "n_folds_scored": 3}
                        for r in READ_AT for L in range(3) for fs in FEATURE_SETS if fs in FEATURE_SETS[:2] or r == "before"],
                       columns=list(E6_AUC_COLUMNS))
    heads = pd.DataFrame([{"rank": 1, "read_at": "before", "layer": 2, "head": 1, "auc_mean": 0.9, "auc_sd": 0.01, "n_folds_scored": 3,
                           "true_mean": 0.3, "made_up_mean": 0.1}], columns=list(E6_HEAD_COLUMNS))
    base = pd.DataFrame([{"feature": f, "n_features": 1, "auc_mean": 0.55, "auc_sd": 0.1, "auc_train_mean": 0.56, "n_folds": 3,
                          "n_folds_scored": 3, "true_mean": 1.0, "made_up_mean": 2.0} for f in BASELINES], columns=list(E6_BASELINE_COLUMNS))
    names = pd.DataFrame(columns=list(E6_NAME_COLUMNS))
    e6 = pd.DataFrame([dict.fromkeys(COLUMNS["E6"], 0)])
    return {entry_file("E6"): e6, entry_file("E6", NAMES): names, entry_file("E6", AUC): auc, entry_file("E6", HEADS): heads,
            entry_file("E6", BASE): base}


def test_best_layer_and_the_readme():
    tables = _tables()
    auc = tables[entry_file("E6", AUC)]
    assert report._best(auc, HIDDEN, "before") == "0.70 (sd 0.02; train 0.90; shuffled 0.52) at layer 2"
    assert report._best(auc, HIDDEN, "last") == "0.70 (sd 0.02; train 0.90) at layer 2"           # no shuffled value there
    assert report._best(auc, HIDDEN) == "0.70 (sd 0.02; train 0.90; shuffled 0.52) at layer 2 (before)"
    assert report._best(auc[auc["layer"] == 0], HIDDEN, "last") == "0.50 (train 0.90) at layer 0"   # no sd with one fold
    assert report._best(auc.iloc[:0], HIDDEN) == "none"
    card = {"run_id": "r", "one_line_result": "E6: ...", "settings": SETTINGS}
    text = report.recall_states_readme(card, tables, COUNTS)
    assert "| hidden | 0.70 (sd 0.02; train 0.90; shuffled 0.52) at layer 2 | 0.70 (sd 0.02; train 0.90) at layer 2 | 0.70 (sd 0.02; train 0.90) at layer 2 |" in text
    assert "| lens_logp | 0.50 (train 0.90) at layer 0 | none | none |" in text                 # the lens: before only
    assert "selected over every layer (3) with 3-fold cross-validation" in text
    assert "## Baselines to beat" in text and "entropy_last_layer" in text and "limit 5 papers" in text
    assert "3 true, 4 made-up" in text and "count >= 7" in text and "`e6_hidden.pt`" in text and "bfloat16" in text
    assert "1 not found in the text, 2 with no token" in text and "1 answers whose token count is not the filter run's" in text
    assert "Shuffled-label null of the best head (2 shuffles" in text and "0.595 on average and 0.610 at most" in text
    assert "2 label shuffles" in text and "about 41 MB" in text
    assert "## Code changes accepted" not in text and "counts_recovered" not in text
    for name in tables:
        assert f"`{name}`:" in text
    assert "| `auc_mean`, `auc_sd` |" in text and "| `surname`, `surname_count` |" in text   # columns sharing a meaning share a row
    assert "| `auc_shuffled` |" in text and "| `span_kind` |" in text and "| `retokenised` |" in text
    assert "(not in the stage README)" not in text


def test_the_readme_states_a_missing_null_recovered_counts_and_accepted_code_changes():
    tables = _tables()
    card = {"run_id": "r", "one_line_result": "E6: ...", "settings": {**SETTINGS, "n_label_shuffles": 0},
            "code_changes_accepted": [{"from": "a" * 40, "to": "b" * 40, "files": ["src/elm/x.py"], "reason": "only the tail", "date": "2026-10-21"}]}
    text = report.recall_states_readme(card, tables, {**COUNTS, "heads_shuffled_max": [], "counts_recovered": 1})
    assert "No shuffled-label null of the best head (n_label_shuffles 0)" in text
    assert "computed again from the answers and the names table (`counts_recovered`)" in text
    assert "## Code changes accepted" in text and "reason: only the tail" in text
