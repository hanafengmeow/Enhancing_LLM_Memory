"""How a judge run is read back, and that its columns are documented."""

import gzip
import json
import re
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError

from starts_choice.judge.results import LABEL_MEANING, LABELS, VERDICT_COLUMNS, load_verdicts, run_of_tag

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def _run(root: Path, rows: list[dict], status="complete", written=None) -> Path:
    d = root / "data" / "runs" / "judge" / "2026-11-30_qwen3-32b_x"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": status, "settings": {},
                                            "written": {"judge": len(rows) if written is None else written}}))
    with gzip.open(d / "verdicts.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return d


def _row(pid, labels):
    return {"paper_id": pid, "n_candidates": len(labels), "labels": labels, "names": [None] * len(labels)}


def test_the_labels_have_a_meaning_each():
    assert LABELS == ("names", "names_plus_text", "no_names", "broken") and set(LABEL_MEANING) == set(LABELS)


def test_load_verdicts_and_what_it_refuses(data_root):
    d = _run(data_root, [_row("p1", ["names", "broken"]), _row("p2", ["no_names"])])
    got = load_verdicts(f"judge/{d.name}")
    assert list(got["verdicts"]) == ["p1", "p2"] and got["verdicts"]["p1"]["labels"] == ["names", "broken"]
    with pytest.raises(UpstreamError, match="not a run of the judge step"):
        load_verdicts("answer/x")


@pytest.mark.parametrize("rows, kw, message", [
    ([_row("p1", ["names"]), _row("p1", ["names"])], {}, "two rows of paper p1"),
    ([_row("p1", ["maybe"])], {}, "does not hold one label"),
    ([{**_row("p1", ["names"]), "n_candidates": 2}], {}, "does not hold one label"),
    ([_row("p1", ["names"])], {"written": 2}, "1 rows, run.json recorded 2"),
    ([_row("p1", ["names"])], {"status": "started"}, "no complete judge run")])
def test_a_run_that_does_not_fit_is_refused(data_root, rows, kw, message):
    d = _run(data_root, rows, **kw)
    with pytest.raises(UpstreamError, match=message):
        load_verdicts(f"judge/{d.name}")


def test_the_one_complete_run_of_a_tag_is_found(data_root):
    """What the lists step asks for: the complete judge run of a tag, whatever its date; none or two are refused."""
    def run(name, status="complete"):
        d = data_root / "data" / "runs" / "judge" / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": status, "settings": {}}))
        return d
    with pytest.raises(UpstreamError, match="0 complete runs tagged x under judge/"):
        run_of_tag("x", "qwen3-32b")
    first = run("2026-11-30_qwen3-32b_x")
    run("2026-11-30_qwen3-32b_x-smoke5"), run("2026-12-01_qwen3-32b_x", status="started"), run("2026-11-30_other_x")
    assert run_of_tag("x", "qwen3-32b") == first
    run("2026-12-02_qwen3-32b_x")
    with pytest.raises(UpstreamError, match="2 complete runs tagged x .*2026-11-30_qwen3-32b_x, judge/2026-12-02_qwen3-32b_x"):
        run_of_tag("x", "qwen3-32b")


def test_every_column_is_in_the_step_readme_s_metrics_table():
    text = (FOLDER / "src" / "starts_choice" / "judge" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    assert not set(VERDICT_COLUMNS) - set(re.findall(r"`([a-z_]+)`", metrics))
