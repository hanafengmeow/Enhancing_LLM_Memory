"""What a steer run leaves for the later stages (elm.stages.steer.results): the constants and the loaders."""

import json

import pandas as pd

from elm.stages.steer import results


def test_constants():
    assert results.BASELINE == "baseline" and results.MODES == ("score", "first_name", "answers")
    assert results.ROW_FILES == {"score": "scores.jsonl", "first_name": "first_names.jsonl", "answers": "answers.jsonl"}
    assert results.summary_file("score") == "summary_score.csv"
    assert set(results.WRITTEN_COLUMNS) == {"grid.json", "scores.jsonl", "first_names.jsonl", "answers.jsonl", "summary_<mode>.csv"}
    assert results.SETTING_KEYS[0] == "setting_id" and "batch_id" in results.SCORE_KEYS and "parse_class" in results.ANSWER_KEYS


def test_loaders(tmp_dir):
    grid = [{"setting_id": "baseline"}, {"setting_id": "real-c1-mean-L1-a0.1-p1gen-plus", "kind": "real"}]
    (tmp_dir / results.GRID_FILE).write_text(json.dumps(grid), encoding="utf-8")
    rows = [{"paper_id": "a", "setting_id": "baseline", "margin_all": 0.1}]
    (tmp_dir / results.SCORES_FILE).write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    pd.DataFrame(columns=list(results.SUMMARY_COLUMNS)).to_csv(tmp_dir / results.summary_file("score"), index=False)
    (tmp_dir / results.KEPT_FILE).write_text(json.dumps({"mode": "score", "settings": grid[1:]}), encoding="utf-8")
    assert results.load_grid(tmp_dir) == grid and results.load_scores(tmp_dir)["margin_all"].tolist() == [0.1]
    assert results.load_answers(tmp_dir).empty and results.load_first_names(tmp_dir).empty
    assert tuple(results.load_summary(tmp_dir, "score").columns) == results.SUMMARY_COLUMNS
    assert results.load_kept_settings(tmp_dir)["settings"][0]["kind"] == "real" and results.run_mode(tmp_dir) == "score"
