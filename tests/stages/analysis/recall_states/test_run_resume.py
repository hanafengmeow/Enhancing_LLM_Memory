"""Resuming an E6 run (recall_states/run.py) on the tiny model, with the toy runs of test_run.py: the GPU part done and
the CPU part killed; the counts of a partial card that never got them are computed again, never written as zeros; the
CPU part is continued across a code change only with --accept-code-change (recorded in run.json and the README); and a
names table in the format of commit 57634c2 (no ``panel_kind``, surname counts with the paper's own authors) is
relabelled on --cpu-only from the answers and the papers alone (a repeated true author -> repeat)."""

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

import elm.llm.loading  # noqa: E402
from elm.common import provenance, runs  # noqa: E402
from elm.common.config import ConfigError  # noqa: E402
from elm.common.runs import RunConfigError  # noqa: E402
from elm.stages.analysis import pipeline  # noqa: E402
from elm.stages.analysis.recall_states import measure, run as e6  # noqa: E402
from elm.stages.analysis.recall_states.labels import PANEL_KIND, REPEAT  # noqa: E402
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE  # noqa: E402
from elm.stages.analysis.results import ALL, NAMES, entry_file, load_entry  # noqa: E402

from ..conftest import open_row  # noqa: E402
from .test_run import _run, files_with_token_counts  # noqa: E402


def _gpu_part_only(tmp_dir, tiny_model, tokenizer, monkeypatch, **kw):
    """The run killed in its CPU part once: the states and the partial card are left, the next call goes on."""
    real, state = e6.probe_tables, {"fail": True}

    def flaky(*a, **k):
        if state["fail"]:
            state["fail"] = False
            raise RuntimeError("killed in the CPU part")
        return real(*a, **k)
    monkeypatch.setattr(e6, "probe_tables", flaky)
    with pytest.raises(RuntimeError, match="killed in the CPU part"):
        _run(tmp_dir, tiny_model, tokenizer, **kw)
    out = tmp_dir / "out"
    assert json.loads((out / "run.json").read_text())["status"] == "partial" and measure.has_states(out)
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the states are stored: no model is loaded"))
    return out


def test_counts_a_partial_card_never_got_are_computed_again_not_written_as_zeros(tmp_dir, tiny_model, tokenizer, monkeypatch, capsys):
    files = files_with_token_counts(tokenizer, off_by_one=("p_near",))
    reference = _run(tmp_dir / "ref", tiny_model, tokenizer, files=files)
    expected = json.loads((reference / "run.json").read_text())["checks"]["E6"]
    out = _gpu_part_only(tmp_dir, tiny_model, tokenizer, monkeypatch, files=files)
    card = json.loads((out / "run.json").read_text())
    assert card["checks"]["E6"]["n_retokenised"] == 1
    card.pop("checks")                                                   # as if the crash came before the partial card
    (out / "run.json").write_text(json.dumps(card))
    _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out, files=files)
    counts = json.loads((out / "run.json").read_text())["checks"]["E6"]
    assert counts["counts_recovered"] == 1 and "computed again from the answers" in capsys.readouterr().out
    for key in ("n_papers_asked", "n_without_answer", "n_mixed", "n_weak", "n_not_in_text", "n_unlabelled", "n_fallback", "n_retokenised",
                "n_papers_no_title", "n_no_token", "n_papers", "n_names", "n_true", "n_made_up", "n_repeat", "n_split_half"):
        assert counts[key] == expected[key], key
    assert "counts_recovered" in (out / "README.md").read_text()


def test_the_cpu_part_is_continued_across_a_code_change_only_when_accepted(tmp_dir, tiny_model, tokenizer, monkeypatch):
    """GPU part done, CPU part failed, the fix touched src/: without --accept-code-change the folder is refused (the
    only way out would be a second GPU run); with a reason the CPU part completes and run.json and the README record
    the acceptance. Before any states are stored the flag is refused: nothing complete is kept."""
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)
    start, later = "a" * 40, "b" * 40
    monkeypatch.setattr(runs, "git_info", lambda: {"git_commit": start, "code_warning": None})
    out = _gpu_part_only(tmp_dir, tiny_model, tokenizer, monkeypatch)
    assert json.loads((out / "run.json").read_text())["git_commit"] == start
    monkeypatch.setattr(runs, "git_info", lambda: {"git_commit": later, "code_warning": None})
    monkeypatch.setattr(runs, "output_changes", lambda old, new, experiment=None: ["src/elm/stages/analysis/recall_states/probe.py"])
    with pytest.raises(RunConfigError, match="--accept-code-change REASON"):
        _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out)
    with pytest.raises(ConfigError, match="needs a reason"):
        _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out, accept_code_change=" ")
    reason = "the states are stored; only the probes are recomputed"
    assert _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out, accept_code_change=reason) == out
    card = json.loads((out / "run.json").read_text())
    assert card["status"] == "complete" and card[provenance.ACCEPTED_FIELD][0]["reason"] == reason
    assert card[provenance.ACCEPTED_FIELD][0]["from"] == start and card[provenance.ACCEPTED_FIELD][0]["to"] == later
    assert "## Code changes accepted" in (out / "README.md").read_text()
    with pytest.raises(RunConfigError, match="holds no E6 states"):            # no states yet: the flag is refused
        _run(tmp_dir / "fresh", tiny_model, tokenizer, accept_code_change=reason)
    assert not (tmp_dir / "fresh" / "out").exists()
    with pytest.raises(ConfigError, match="belong to E6"):                      # the flag is E6's
        pipeline.run_analysis(filter_run="filter/x", entries=["A1"], accept_code_change=reason, run_dir=tmp_dir / "o")


def test_a_names_table_of_commit_57634c2_is_relabelled_on_cpu_only(tmp_dir, tiny_model, tokenizer, monkeypatch):
    """The GPU part of 2026-10-21 (commit 57634c2) left e6_names.csv without ``panel_kind`` and with surname counts that
    include the paper's own authors; the CPU part then failed. --cpu-only relabels the stored rows from the answers and
    the papers alone (no model): p_cut's "A. Adams", which the panel counts made-up because Ann Adams is already paired,
    becomes ``repeat`` and is left out of every AUC; the surname counts leave the paper's own authors out; the table
    is written again with ``panel_kind``."""
    files = files_with_token_counts(tokenizer)
    files["open_results.jsonl"] = [open_row("p_cut", text="Xavier Xu; Ann Adams; A. Adams; Yara Yo", finish_reason="length")
                                   if r["paper_id"] == "p_cut" else r for r in files["open_results.jsonl"]]
    out = _gpu_part_only(tmp_dir, tiny_model, tokenizer, monkeypatch, files=files)
    names_file = out / entry_file("E6", NAMES)
    stored = pd.read_csv(names_file, dtype={"paper_id": str, "citation_bin": str, "before_token": str, "first_token": str},
                         keep_default_na=False, na_values=[])
    assert stored[stored["paper_id"] == "p_cut"]["name"].tolist() == ["Xavier Xu", "Ann Adams", "A. Adams"]
    old = stored.drop(columns=[PANEL_KIND])                                       # the format of commit 57634c2
    old["surname_count"] = old["surname_count"] + (old["kind"] == TRUE).astype(int)   # its count included the own authors
    old.to_csv(names_file, index=False)
    assert _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out, cpu_only=True, files=files) == out
    names = load_entry(out, "E6", NAMES)
    cut = names[names["paper_id"] == "p_cut"]
    assert cut["kind"].tolist() == [MADE_UP, TRUE, REPEAT] and cut[PANEL_KIND].tolist() == [MADE_UP, TRUE, MADE_UP]
    assert names["surname_count"].tolist() == stored["surname_count"].tolist()   # own authors out again
    card = json.loads((out / "run.json").read_text())
    counts = card["checks"]["E6"]
    assert card["status"] == "complete" and counts["n_repeat"] == 1 and counts["n_made_up"] == 3 and counts["n_true"] == 3
    assert counts["n_by_subset"][ALL]["n_names"] == 6 and load_entry(out, "E6").iloc[0]["n_repeat"] == 1
    assert "1 `repeat`" in (out / "README.md").read_text()
