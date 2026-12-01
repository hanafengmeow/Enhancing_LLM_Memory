"""Finding a step's runs by their tag: the complete ones and the others, the exact tag only."""

import json

from starts_choice.common.tagged_runs import runs_of_tag


def test_the_runs_of_a_tag_are_split_into_complete_and_other(data_root):
    def run(step, name, status="complete"):
        d = data_root / "data" / "runs" / step / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": status, "settings": {}}))
        return d
    assert runs_of_tag("judge", "qwen3-32b", "x") == ([], [])                       # no folder of the step at all
    a, b = run("judge", "2026-11-30_qwen3-32b_x"), run("judge", "2026-12-02_qwen3-32b_x")
    started = run("judge", "2026-12-01_qwen3-32b_x", status="started")
    run("judge", "2026-11-30_qwen3-32b_x-smoke5"), run("judge", "2026-11-30_other_x"), run("answer", "2026-11-30_qwen3-32b_x")
    bare = data_root / "data" / "runs" / "judge" / "2026-12-03_qwen3-32b_x"
    bare.mkdir()                                                                     # a folder without a run card
    (data_root / "data" / "runs" / "judge" / "2026-12-04_qwen3-32b_x").write_text("a file, no run")
    assert runs_of_tag("judge", "qwen3-32b", "x") == ([a, b], [started, bare])
    assert runs_of_tag("judge", "qwen3-32b", "x-smoke5")[0][0].name == "2026-11-30_qwen3-32b_x-smoke5"
    assert [p.parent.name for p in runs_of_tag("answer", "qwen3-32b", "x")[0]] == ["answer"]
