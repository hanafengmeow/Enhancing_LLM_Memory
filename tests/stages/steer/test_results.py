"""What a steer run leaves for Step 4 (elm.stages.steer.results)."""

import json

from elm.stages.steer import results


def test_loaders_read_the_run_files(tmp_dir):
    rows = [{k: 0 for k in results.RESULT_KEYS} | {"paper_id": "a", "vector": "none"}]
    (tmp_dir / results.RESULTS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_dir / results.COMPARISON_FILE).write_text(",".join(results.COMPARISON_COLUMNS) + "\n", encoding="utf-8")
    assert list(results.load_results(tmp_dir)["paper_id"]) == ["a"]
    assert tuple(results.load_comparison(tmp_dir).columns) == results.COMPARISON_COLUMNS
    assert results.BASELINE == "none"
