"""What a gap run leaves for the vectors stage: the margins (elm.stages.gap.results)."""

import json

from elm.stages.gap.results import RESULTS_FILE, load_margins


def test_load_margins_skips_papers_without_one(tmp_dir):
    rows = [{"paper_id": "a", "margin": -1.5}, {"paper_id": "b", "margin": None}, {"paper_id": "c", "margin": 0}]
    (tmp_dir / RESULTS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert load_margins(tmp_dir) == {"a": -1.5, "c": 0.0}
    assert load_margins(tmp_dir / "missing") == {}
