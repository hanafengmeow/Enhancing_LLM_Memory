"""Resuming a vectors run (elm.stages.vectors.pipeline, assemble): a re-run loads the model only for what the folder
lacks and keeps its vectors, the GPU job and the CPU job of submit.sh --checks-job (--no-checks, then --checks-only), and
a run killed in its CPU tail finished at a later code commit only with --accept-code-change (2026-10-15)."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.vectors import pipeline  # noqa: E402
from elm.stages.vectors.diffs import diffs_file, load_collected  # noqa: E402
from elm.stages.vectors.results import CHECKS_FILE, TYPICAL_NORM_FILE, load_vectors  # noqa: E402

from .test_pipeline import GRID, patched  # noqa: E402, F401


def test_run_vectors_resumes_and_compares_with_another_run(patched, toy_runs, tiny_model, tokenizer, monkeypatch, capsys):
    """A re-run whose differences, states and typical norm are stored loads no model (2026-10-15: the pilot job
    killed in the checks is finished without a GPU), keeps its vector files, and only redoes the checks and the
    report; one that lacks a file loads the model for that file alone."""
    import elm.llm.loading
    first = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    before = load_collected(diffs_file(first, "c1"))["diff"].clone()
    stamps = {f.name: f.stat().st_mtime_ns for f in first.glob("vectors_*.pt")}
    (first / CHECKS_FILE).unlink()
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("nothing is left for the model: it must not be loaded"))
    again = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    assert torch.equal(load_collected(diffs_file(again, "c1"))["diff"], before)                # nothing recomputed
    assert {f.name: f.stat().st_mtime_ns for f in again.glob("vectors_*.pt")} == stamps      # the vectors kept
    assert (again / CHECKS_FILE).exists() and runs.read_run_card(again)["status"] == "complete"
    out = capsys.readouterr().out
    assert "nothing left for the model" in out and "no model is loaded" in out and "vector files and manifest.csv of this run are kept" in out
    assert pipeline.model_work(again, "c1", [], []) == {}
    (again / TYPICAL_NORM_FILE).unlink()                                                        # one file missing: the model, for it
    assert pipeline.model_work(again, "c1", [], []) == {TYPICAL_NORM_FILE: 1}
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))
    pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)
    assert (again / TYPICAL_NORM_FILE).exists() and "for the model: typical_norm.csv: 1" in capsys.readouterr().out
    second = pipeline.run_vectors("c2", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c2"), split_tag="toy", grid=GRID,
                                  compare_runs=[str(first)])
    c = pd.read_csv(second / CHECKS_FILE)
    assert set(c[c["check"] == "cosine_methods"]["other"]) == {f"{first}:{a}" for a in ("mean", "wmean", "median", "pca")}
    with pytest.raises(runs.RunConfigError, match="different settings"):
        pipeline.run_vectors("c2", model="qwen3-0.6b", run_dir=str(toy_runs.dir / "c1"), split_tag="toy", grid=GRID)


def test_a_killed_tail_is_finished_at_a_later_commit_only_with_an_accepted_code_change(patched, toy_runs, monkeypatch):
    """2026-10-15: the runs a and c_mid, written by commit 51da00d (tensors complete) and OOM-killed in the checks,
    are finished at commit 96c820d: refused as every run is when a row-changing file differs, unless the user passes
    --accept-code-change REASON; then run.json records the decision and the README states it (no model is loaded)."""
    import elm.llm.loading
    run_dir = toy_runs.dir / "killed"
    done = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, no_checks=True)
    card = runs.read_run_card(done)
    started = card["git_commit"]
    if started is None:
        pytest.skip("not a git checkout: no commit to compare")
    later = "f" * 40 if started != "f" * 40 else "e" * 40
    monkeypatch.setattr(runs, "git_info", lambda: {"git_commit": later, "code_warning": None})
    monkeypatch.setattr(runs, "output_changes", lambda old, new, experiment=None: ["scripts/vectors/build.py", "src/elm/stages/vectors/checks.py"])
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the tensors are complete: no model is loaded"))
    with pytest.raises(runs.RunConfigError, match=f"commit {started[:9]}.*now at commit {later[:9]}.*differ: scripts/vectors/build.py, "
                                                 "src/elm/stages/vectors/checks.py.*--accept-code-change REASON"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, checks_only=True)
    assert runs.read_run_card(done)["status"] == "partial" and not (done / CHECKS_FILE).exists()      # nothing written
    reason = "the differences, states and typical norm are complete; the tail recomputes the vectors and checks from them"
    out = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, checks_only=True,
                               accept_code_change=reason)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and (out / CHECKS_FILE).exists()
    [a] = card["code_changes_accepted"]
    assert (a["from"], a["to"], a["files"], a["reason"]) == (started, later, ["scripts/vectors/build.py", "src/elm/stages/vectors/checks.py"], reason)
    assert [s["git_commit"] for s in card["segments"]] == [started, later]
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "## Code changes accepted" in readme and f"`{started[:9]}` -> `{later[:9]}`" in readme and reason in readme
    assert "scripts/vectors/build.py" in readme


def test_no_checks_then_checks_only_split_a_run_between_two_jobs(patched, toy_runs, monkeypatch, capsys):
    """submit.sh --checks-job: the GPU job runs with --no-checks (vectors and typical norm, run.json partial, no
    checks.csv, no README), the CPU job with --checks-only (no model: refused while anything is left for it)."""
    import elm.llm.loading
    run_dir = toy_runs.dir / "two_jobs"
    with pytest.raises(runs.RunConfigError, match=r"not ready for --checks-only \(build papers: 3, tune papers: 2, typical_norm.csv: 1, no run.json\)"):   # nothing computed yet
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, checks_only=True)
    out = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, no_checks=True)
    card = runs.read_run_card(out)
    assert card["status"] == "partial" and "checks and the README are pending" in card["one_line_result"]
    assert len(load_vectors(out)) == 6 and (out / TYPICAL_NORM_FILE).exists() and (out / "manifest.csv").exists()
    assert not (out / CHECKS_FILE).exists() and not (out / "README.md").exists()
    assert "model released before the CPU part" in capsys.readouterr().out
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("--checks-only never loads a model"))
    done = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, checks_only=True)
    card = runs.read_run_card(done)
    assert card["status"] == "complete" and card["n_papers"] == 3 and "pending" not in card["one_line_result"]
    assert (done / CHECKS_FILE).exists() and (done / "README.md").exists()
    assert "peak memory of this process" in capsys.readouterr().out
    (done / "run.json").unlink()                                                                # the tensors without a card
    with pytest.raises(runs.RunConfigError, match=r"not ready for --checks-only \(no run.json\)"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(run_dir), split_tag="toy", grid=GRID, checks_only=True)
