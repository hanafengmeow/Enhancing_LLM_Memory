"""The files of an analysis run (stages/analysis/results.py): one csv per entry, named by the entry id, every column
listed; the loader gives None for a skipped entry (run.json -> skipped says why)."""

from elm.stages.analysis.results import (AUC, BASELINES, COLUMNS, CONTROLS, ENTRIES, EXAMPLE_ENTRIES, FILTER_ENTRIES, HEADS,
                                         MAXIMA, MODEL_ENTRIES, NAMES, POSITIONS, SETTINGS, STEER_ENTRIES, VECTORS_ENTRIES, WRITTEN_COLUMNS,
                                         entry_file, load_entry)


def test_one_file_per_entry():
    assert entry_file("A1") == "a1.csv" and entry_file("B4", POSITIONS) == "b4_positions.csv"
    assert set(COLUMNS) == set(ENTRIES) and len(WRITTEN_COLUMNS) == len(ENTRIES) + 9     # b4_positions, e5_settings, e5_controls, e6_names, _auc, _heads, _baselines, _maxima, e7_recall
    assert entry_file("E5", SETTINGS) == "e5_settings.csv" and entry_file("E5", CONTROLS) == "e5_controls.csv"
    assert [entry_file("E6", p) for p in (NAMES, AUC, HEADS, BASELINES, MAXIMA)] == ["e6_names.csv", "e6_auc.csv", "e6_heads.csv",
                                                                                      "e6_baselines.csv", "e6_maxima.csv"]
    assert sorted(FILTER_ENTRIES + STEER_ENTRIES + MODEL_ENTRIES) == sorted(ENTRIES) and MODEL_ENTRIES == ("E6",)
    assert FILTER_ENTRIES[-1] == "E7" and VECTORS_ENTRIES == ("E4", "E7")   # E7 is a filter-run entry after E5 and E6
    assert EXAMPLE_ENTRIES == tuple(e for e in ENTRIES if e[0] in "ABD")   # C and E entries show no answer text


def test_a_run_with_the_old_group_names_is_read_with_the_new_ones(tmp_dir):
    """An analysis run before 2026-10-18 (its files are never edited): d4.csv names the columns n_target, target_share,
    n_control, n_guard, n_excluded, n_target_tight ...; e4.csv names the subsets target, control_same_false_team,
    control_other. load_entry returns today's names; a file with today's names comes back unchanged."""
    import pandas as pd
    old = {"bin": ["all"], "n": [3], "n_target": [1], "target_share": [0.33], "n_target_r0": [1], "n_target_r1": [0],
           "n_control": [1], "n_guard": [1], "n_excluded": [0], "n_target_tight": [1], "target_share_tight": [0.33]}
    pd.DataFrame(old).to_csv(tmp_dir / entry_file("D4"), index=False)
    assert tuple(load_entry(tmp_dir, "D4").columns) == COLUMNS["D4"]
    pd.DataFrame({"vectors_run": ["v"] * 3, "subset": ["target", "control_same_false_team", "control_other"]}).to_csv(
        tmp_dir / entry_file("E4"), index=False)
    assert load_entry(tmp_dir, "E4")["subset"].tolist() == ["known", "unknown_same_false_team", "unknown_other"]
    load_entry(tmp_dir, "D4").to_csv(tmp_dir / entry_file("D4"), index=False)
    assert tuple(load_entry(tmp_dir, "D4").columns) == COLUMNS["D4"]


def test_loaders(tmp_dir):
    (tmp_dir / "a1.csv").write_text("bin,n\n0-2,3\n")
    assert load_entry(tmp_dir, "A1")["bin"].tolist() == ["0-2"]          # bins stay text
    assert load_entry(tmp_dir, "B2") is None
