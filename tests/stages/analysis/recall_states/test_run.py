"""E6 end to end (recall_states/run.py) on the tiny model: a toy filter run whose answers to p_near, p_cut and p_dflt2
are mixed (conftest PAPERS), a toy split that puts the toy papers in build / known, and a toy label run that names the
filter run. The run writes the names table, the tensors, the AUC tables, run.json and README.md; a second call reads
the stored states and loads no model (--cpu-only); the counts of a partial card that never got them are computed
again; the CPU part is continued across a code change only with --accept-code-change; the refusals: options missing,
E6 next to other entries, its options without E6, a split labelled from another filter run, another model than the
filter run's, --cpu-only before the GPU part, --accept-code-change before the GPU part, a states run of other papers."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

import elm.llm.loading  # noqa: E402
from elm.common import provenance, runs  # noqa: E402
from elm.common.config import ConfigError, runs_dir, splits_dir  # noqa: E402
from elm.common.runs import RunConfigError, UpstreamError  # noqa: E402
from elm.llm.scoring import candidate_offsets  # noqa: E402
from elm.stages.analysis import pipeline  # noqa: E402
from elm.stages.analysis.recall_states import measure, run as e6  # noqa: E402
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE  # noqa: E402
from elm.stages.analysis.results import AUC, BASELINES, HEADS, NAMES, entry_file, load_entry  # noqa: E402
from elm.stages.filter.results import OPEN_FILE, open_prompt  # noqa: E402
from elm.stages.split.results import PART_COLUMNS, SPLIT_FILE  # noqa: E402

from ..conftest import PAPERS, toy_files, toy_papers, write_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
OPTIONS = {"batch_size": 2, "n_folds": 3, "n_common_surnames": 2, "seed": 0, "probe_l2": 1.0, "probe_iters": 30, "n_label_shuffles": 2}
MIXED = ("p_near", "p_cut", "p_dflt2")        # the toy answers with a true author and a made-up name


def write_split_and_label(name: str, filter_ref: str, label_filter: str | None = None) -> None:
    """A split whose every toy paper is build / known, and its label run naming ``label_filter`` (default the
    filter run) as upstream, both under the test data root."""
    folder = splits_dir() / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"paper_id": p, "citation_bin": PAPERS[p][0], "group": "known", "block_id": i, "part": "build"}
                  for i, p in enumerate(PAPERS)], columns=list(PART_COLUMNS)).to_csv(folder / SPLIT_FILE, index=False)
    label = runs_dir("label") / f"2026-10-18_qwen3-32b_{name}"
    label.mkdir(parents=True, exist_ok=True)
    (label / "run.json").write_text(json.dumps({"run_id": label.name, "step": "label", "status": "complete", "model": "Qwen/Qwen3-32B",
                                                "upstream_runs": [label_filter or filter_ref]}))
    (folder / "card.json").write_text(json.dumps({"name": name, "source_run": f"label/{label.name}", "label_run": f"label/{label.name}"}))


def files_with_token_counts(tokenizer, off_by_one=()):
    """The toy filter files with each answer's ``n_tokens`` as the filter run would store it (the re-tokenised
    count), plus one for the papers in ``off_by_one`` (a decode -> encode that did not round-trip)."""
    files = toy_files()
    papers = {p["paper_id"]: p for p in toy_papers()}
    for r in files[OPEN_FILE]:
        paper = papers[r["paper_id"]]
        prompt = open_prompt(tokenizer, paper["title"], paper["year"])
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        r["n_tokens"] = len(candidate_offsets(tokenizer, prompt, ids, r["generated_text"])[0]) + int(r["paper_id"] in off_by_one)
    return files


def _run(tmp_dir, tiny_model, tokenizer, name="toy-e6", limit=None, options=OPTIONS, loaded=True, files=None, **kw):
    flt = write_run(tmp_dir / "filter", files or toy_files())
    write_split_and_label(name, str(flt), kw.pop("label_filter", None))
    kw.setdefault("run_dir", tmp_dir / "out")
    return pipeline.run_analysis(filter_run=str(flt), entries=["E6"], split_tag=name, parts=["build"], groups=["known"], limit=limit,
                                 recall=options, papers=toy_papers(), loaded=(tiny_model, tokenizer) if loaded else None, **kw)


def test_the_run_writes_every_file_and_reads_its_states_again_without_a_model(tmp_dir, tiny_model, tokenizer, monkeypatch):
    out = _run(tmp_dir, tiny_model, tokenizer, files=files_with_token_counts(tokenizer, off_by_one=("p_cut",)))
    card = json.loads((out / "run.json").read_text())
    assert card["status"] == "complete" and card["entries_done"] == ["E6"] and card["step"] == "analysis"
    s = card["settings"]
    assert s["parts"] == ["build"] and s["groups"] == ["known"] and s["limit"] is None and s["n_folds"] == 3 and s["states_run"] is None
    assert s["n_label_shuffles"] == 2
    assert set(card["inputs"]) == {"papers", "open", "split"} and len(card["upstream_runs"]) == 2
    counts = card["checks"]["E6"]
    assert counts["n_papers_asked"] == len(PAPERS) and counts["n_mixed"] == 3 and counts["n_papers"] == 3
    assert (counts["n_true"], counts["n_made_up"], counts["n_weak"], counts["n_not_in_text"], counts["n_no_token"]) == (3, 3, 0, 0, 0)
    assert (counts["n_fallback"], counts["n_retokenised"], counts["n_papers_no_title"]) == (0, 1, 0) and "counts_recovered" not in counts
    assert counts["n_layers"] == 3 and counts["n_heads"] == 2 and counts["d_model"] == 32 and counts["common_surname_min_count"] >= 1
    assert len(counts["heads_shuffled_max"]) == 2 and all(0.5 <= v <= 1.0 for v in counts["heads_shuffled_max"])
    names = load_entry(out, "E6", NAMES)
    assert sorted(set(names["paper_id"])) == sorted(MIXED) and names["kind"].tolist().count(TRUE) == 3
    assert names[names["paper_id"] == "p_cut"]["name"].tolist() == ["Xavier Xu", "Ann Adams"]      # the cut name is not read
    assert names[names["paper_id"] == "p_cut"]["kind"].tolist() == [MADE_UP, TRUE]
    assert names[names["paper_id"] == "p_cut"]["retokenised"].tolist() == [1, 1] and names["retokenised"].sum() == 2
    assert (names["span_kind"] == "verbatim").all()
    e6 = load_entry(out, "E6")
    assert e6.iloc[0]["n_names"] == 6 and e6.iloc[0]["n_papers"] == 3 and e6.iloc[0]["n_retokenised"] == 1
    auc = load_entry(out, "E6", AUC)
    assert set(auc["read_at"]) == set(measure.READ_AT) and auc["layer"].max() == 2 and (auc["n_folds"] == 3).all()
    assert auc["auc_train_mean"].notna().any() and auc["auc_shuffled"].notna().sum() == 2 * 3 + 3
    heads = load_entry(out, "E6", HEADS)
    assert len(heads) == 3 * 3 * 2 and heads["rank"].iloc[0] == 1
    base = load_entry(out, "E6", BASELINES)
    assert base["feature"].tolist() == ["position", "common_surname", "entropy_last_layer"]
    assert measure.has_states(out)
    readme = (out / "README.md").read_text()
    assert "recall states" in readme and "3 true, 3 made-up" in readme and "`e6_heads.csv`" in readme and "| `auc_mean`, `auc_sd` |" in readme
    assert "## Baselines to beat" in readme and "Shuffled-label null of the best head (2 shuffles" in readme
    # the same call again: the states are there, no model is loaded (loaded=None), the tables are rebuilt the same
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the states are stored: no model is loaded"))
    again = _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out)
    assert again == out and load_entry(out, "E6", AUC).equals(auc)
    assert json.loads((out / "run.json").read_text())["checks"]["E6"]["heads_shuffled_max"] == counts["heads_shuffled_max"]
    # and with --cpu-only
    assert _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out, cpu_only=True) == out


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
    for key in ("n_papers_asked", "n_without_answer", "n_mixed", "n_weak", "n_not_in_text", "n_fallback", "n_retokenised",
                "n_papers_no_title", "n_no_token", "n_papers", "n_names", "n_true", "n_made_up"):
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


def test_the_script_takes_the_code_change_option():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "analysis" / "run.py"), "--help"], capture_output=True, text=True,
                         check=True, cwd=ROOT).stdout
    assert "--accept-code-change REASON" in out


def test_a_limit_takes_evenly_spaced_mixed_answers_and_a_states_run_feeds_another_run(tmp_dir, tiny_model, tokenizer):
    out = _run(tmp_dir, tiny_model, tokenizer, limit=2, options={**OPTIONS, "n_folds": 2})
    card = json.loads((out / "run.json").read_text())
    assert card["settings"]["limit"] == 2 and card["checks"]["E6"]["n_papers"] == 2 and card["checks"]["E6"]["n_mixed"] == 3
    assert set(load_entry(out, "E6", NAMES)["paper_id"]) == {"p_near", "p_dflt2"}          # the first and the last mixed
    flt = card["settings"]["filter_run"]

    def again(limit, run_dir, **kw):      # the same filter run and split, other probe settings, no model
        return pipeline.run_analysis(filter_run=flt, entries=["E6"], split_tag="toy-e6", parts=["build"], groups=["known"], limit=limit,
                                     recall={**OPTIONS, "n_folds": 2, "probe_iters": 10}, papers=toy_papers(), states_run=str(out),
                                     run_dir=run_dir, **kw)
    other = again(2, tmp_dir / "b_out")
    card = json.loads((other / "run.json").read_text())
    assert card["settings"]["states_run"] == str(out) and len(card["upstream_runs"]) == 3 and card["settings"]["probe_iters"] == 10
    assert any(k.startswith("states:") for k in card["inputs"]) and not (other / measure.HIDDEN_FILE).exists()
    assert load_entry(other, "E6", NAMES).equals(load_entry(out, "E6", NAMES))
    with pytest.raises(UpstreamError, match="limit"):                                     # other papers than this run's
        again(1, tmp_dir / "c_out")


def test_refusals(tmp_dir, tiny_model, tokenizer):
    with pytest.raises(ConfigError, match="missing"):
        _run(tmp_dir / "a", tiny_model, tokenizer, options={k: v for k, v in OPTIONS.items() if k != "seed"})
    for bad in ({**OPTIONS, "n_folds": 1}, {**OPTIONS, "batch_size": 0}, {**OPTIONS, "probe_l2": 0}, {**OPTIONS, "seed": True},
                {**OPTIONS, "extra": 1}, {**OPTIONS, "n_label_shuffles": -1}, {**OPTIONS, "n_label_shuffles": 1.5}):
        with pytest.raises(ConfigError):
            e6.check_options(bad)
    assert e6.check_options(OPTIONS) == OPTIONS and e6.check_options({**OPTIONS, "n_label_shuffles": 0})["n_label_shuffles"] == 0
    flt = write_run(tmp_dir / "filter", toy_files())
    with pytest.raises(ConfigError, match="run of its own"):
        pipeline.run_analysis(filter_run=str(flt), entries=["A1", "E6"], papers=toy_papers(), run_dir=tmp_dir / "o1")
    with pytest.raises(ConfigError, match="belong to E6"):
        pipeline.run_analysis(filter_run=str(flt), split_tag="x", papers=toy_papers(), run_dir=tmp_dir / "o2")
    with pytest.raises(ConfigError, match="filter run"):
        pipeline.run_analysis(entries=["E6"], recall=OPTIONS, run_dir=tmp_dir / "o3")
    with pytest.raises(ConfigError, match="split"):
        pipeline.run_analysis(filter_run=str(flt), entries=["E6"], recall=OPTIONS, papers=toy_papers(), run_dir=tmp_dir / "o4")
    with pytest.raises(UpstreamError, match="labelled"):                                  # the split's label run is of another filter run
        _run(tmp_dir / "b", tiny_model, tokenizer, name="toy-e6-other", label_filter="filter/some-other-run")
    with pytest.raises(RunConfigError, match="cpu-only"):
        _run(tmp_dir / "c", tiny_model, tokenizer, loaded=False, cpu_only=True)
    assert not any((runs_dir("analysis")).glob("*")) if runs_dir("analysis").exists() else True   # nothing under the data root's runs


def test_the_loaded_model_must_be_the_filter_runs(tmp_dir, tiny_model, tokenizer, capsys):
    card = {"settings": {"model_revision": "abc", "chat_template_sha256": "def"}}
    with pytest.raises(UpstreamError, match="chat_template_sha256"):
        e6.check_identity(card, {"model_revision": None, "chat_template_sha256": "xyz"})
    assert e6.check_identity(card, {"model_revision": None, "chat_template_sha256": "def"}) == ["chat_template_sha256"]   # an unknown revision is not compared
    assert "compared with the filter run's on chat_template_sha256" in capsys.readouterr().out
    assert e6.check_identity({"settings": {}}, {"model_revision": "x", "chat_template_sha256": "y"}) == []
    assert "on NO key" in capsys.readouterr().out                                           # the filter run recorded none: said, not silent
    flt = write_run(tmp_dir / "filter", toy_files())
    flt_card = json.loads((flt / "run.json").read_text())
    flt_card["settings"]["chat_template_sha256"] = "not-the-tiny-models"
    (flt / "run.json").write_text(json.dumps(flt_card))
    write_split_and_label("toy-e6-id", str(flt))
    with pytest.raises(UpstreamError, match="chat template"):
        pipeline.run_analysis(filter_run=str(flt), entries=["E6"], split_tag="toy-e6-id", parts=["build"], groups=["known"],
                              recall=OPTIONS, papers=toy_papers(), loaded=(tiny_model, tokenizer), run_dir=tmp_dir / "out")


def test_select_mixed_counts_and_limits():
    papers = toy_papers()
    rows = {r["paper_id"]: r for r in toy_files()["open_results.jsonl"]}
    selected, counts = e6.select_mixed(papers, rows, None)
    assert [p["paper_id"] for p, *_ in selected] == list(MIXED) and counts["n_mixed"] == 3 and counts["n_without_answer"] == 0
    assert counts["n_papers_asked"] == len(papers) and counts["n_not_in_text"] == 0
    assert [n_tokens for *_, n_tokens in selected] == [rows[p]["n_tokens"] for p in MIXED]   # the filter run's token count travels along
    selected, counts = e6.select_mixed(papers, {k: v for k, v in rows.items() if k != "p_cut"}, 1)
    assert [p["paper_id"] for p, *_ in selected] == ["p_dflt2"] and counts["n_without_answer"] == 1 and counts["n_mixed"] == 2   # limit 1: the middle one
