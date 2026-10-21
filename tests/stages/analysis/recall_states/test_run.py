"""E6 end to end (recall_states/run.py) on the tiny model: a toy filter run whose answers to p_near, p_cut and p_dflt2
are mixed (conftest PAPERS), a toy split that puts the toy papers in build / known, and a toy label run that names the
filter run. The run writes the names table, the tensors, the AUC tables per subset, the maxima with their null,
run.json and README.md; a second call reads the stored states and loads no model (--cpu-only); a states run feeds
another run with its own batch size recorded; with a limit the names left out count over the selected answers; the
refusals: options missing, E6 next to other entries, its options without E6, a split labelled from another filter
run, another model than the filter run's, --cpu-only before the GPU part, a states run of other papers, fewer mixed
answers than folds (before the model loads), and a refused run leaves no folder. Resuming a run: test_run_resume.py."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

import elm.llm.loading  # noqa: E402
from elm.common.config import ConfigError, runs_dir, splits_dir  # noqa: E402
from elm.common.runs import RunConfigError, UpstreamError  # noqa: E402
from elm.llm.scoring import candidate_offsets  # noqa: E402
from elm.stages.analysis import pipeline  # noqa: E402
from elm.stages.analysis.recall_states import measure, run as e6  # noqa: E402
from elm.stages.analysis.recall_states.labels import PANEL_KIND, REPEAT  # noqa: E402
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE  # noqa: E402
from elm.stages.analysis.recall_states.tables import NOT_RETOKENISED, POS2PLUS  # noqa: E402
from elm.stages.analysis.results import ALL, AUC, BASELINES, HEADS, MAXIMA, NAMES, load_entry  # noqa: E402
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
    assert (counts["n_repeat"], counts["n_split_half"], counts["n_unlabelled"]) == (0, 0, 0) and "heads_shuffled_max" not in counts
    assert 0 <= counts["n_lens_not_top1"] <= 6 and set(counts["n_lens_not_top1_by_kind"]) == {TRUE, MADE_UP, REPEAT, "split_half"}
    assert counts["n_by_subset"][ALL] == {"n_names": 6, "n_true": 3, "n_made_up": 3, "n_papers": 3}
    assert counts["n_by_subset"][POS2PLUS] == {"n_names": 3, "n_true": 3, "n_made_up": 0, "n_papers": 3}    # every toy true name is 2nd
    assert counts["n_by_subset"][NOT_RETOKENISED]["n_names"] == 4                                           # p_cut's 2 names out
    names = load_entry(out, "E6", NAMES)
    assert sorted(set(names["paper_id"])) == sorted(MIXED) and names["kind"].tolist().count(TRUE) == 3
    assert names[PANEL_KIND].tolist() == names["kind"].tolist()                                            # nothing relabelled here
    assert names[names["paper_id"] == "p_cut"]["name"].tolist() == ["Xavier Xu", "Ann Adams"]      # the cut name is not read
    assert names[names["paper_id"] == "p_cut"]["kind"].tolist() == [MADE_UP, TRUE]
    assert names[names["paper_id"] == "p_cut"]["retokenised"].tolist() == [1, 1] and names["retokenised"].sum() == 2
    assert (names["span_kind"] == "verbatim").all()
    e6 = load_entry(out, "E6")
    assert e6.iloc[0]["n_names"] == 6 and e6.iloc[0]["n_papers"] == 3 and e6.iloc[0]["n_retokenised"] == 1
    auc = load_entry(out, "E6", AUC)
    assert set(auc["read_at"]) == set(measure.READ_AT) and auc["layer"].max() == 2 and (auc["n_folds"] == 3).all()
    assert auc["subset"].tolist() == [s for s in (ALL, POS2PLUS, NOT_RETOKENISED) for _ in range(27)]       # 3 x 3 x 2 + 3 x 3 cells
    assert auc["auc_train_mean"].notna().any() and auc["auc_shuffled"].notna().sum() == 27                  # every cell of all
    assert auc.loc[auc["subset"] == POS2PLUS, "auc_mean"].isna().all()                                      # one kind: no AUC
    heads = load_entry(out, "E6", HEADS)
    assert len(heads) == 3 * 3 * 3 * 2 and heads["rank"].iloc[0] == 1
    base = load_entry(out, "E6", BASELINES)
    assert base.loc[base["subset"] == ALL, "feature"].tolist() == ["position", "common_surname", "entropy_last_layer"]
    maxima = load_entry(out, "E6", MAXIMA)
    assert len(maxima) == 3 * (2 * 3 + 3 + 1) and (maxima.loc[maxima["subset"] == ALL, "n_shuffles"] == 2).all()
    assert (maxima.loc[maxima["subset"] == NOT_RETOKENISED, "n_shuffles"] == 0).all()
    assert measure.has_states(out)
    readme = (out / "README.md").read_text()
    assert "recall states" in readme and "3 true, 3 made-up" in readme and "`e6_heads.csv`" in readme and "| `auc_mean`, `auc_sd` |" in readme
    assert "## Baselines to beat" in readme and "## The null of each maximum" in readme and "`e6_maxima.csv`:" in readme
    # the same call again: the states are there, no model is loaded (loaded=None), the tables are rebuilt the same
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the states are stored: no model is loaded"))
    again = _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out)
    assert again == out and load_entry(out, "E6", AUC).equals(auc) and load_entry(out, "E6", MAXIMA).equals(maxima)
    assert load_entry(out, "E6", NAMES).equals(names)
    # and with --cpu-only
    assert _run(tmp_dir, tiny_model, tokenizer, loaded=False, run_dir=out, cpu_only=True) == out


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

    def again(limit, run_dir, **kw):      # the same filter run and split, other probe settings and batch size, no model
        return pipeline.run_analysis(filter_run=flt, entries=["E6"], split_tag="toy-e6", parts=["build"], groups=["known"], limit=limit,
                                     recall={**OPTIONS, "n_folds": 2, "probe_iters": 10, "batch_size": 7}, papers=toy_papers(),
                                     states_run=str(out), run_dir=run_dir, **kw)
    other = again(2, tmp_dir / "b_out")
    card = json.loads((other / "run.json").read_text())
    assert card["settings"]["states_run"] == str(out) and len(card["upstream_runs"]) == 3 and card["settings"]["probe_iters"] == 10
    assert card["settings"]["batch_size"] == OPTIONS["batch_size"]                       # the batch that wrote the states, not 7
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


def test_fewer_mixed_answers_than_folds_and_a_refused_run_leave_no_folder(tmp_dir, tiny_model, tokenizer, monkeypatch):
    """Two mixed answers cannot fill 3 folds grouped by paper: refused before the model loads (the states would be
    stored for nothing). A refused run, the default folder included (no --run-dir), leaves no folder."""
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("refused before the model loads"))
    with pytest.raises(UpstreamError, match="fewer papers than the 3 folds"):
        _run(tmp_dir, tiny_model, tokenizer, limit=2, loaded=False, run_dir=None)
    with pytest.raises(RunConfigError, match="cpu-only"):
        _run(tmp_dir, tiny_model, tokenizer, limit=3, loaded=False, run_dir=None, cpu_only=True)
    assert not runs_dir("analysis").exists() or not any(runs_dir("analysis").glob("*_smoke*"))


def test_with_a_limit_the_names_left_out_count_over_the_selected_answers_only():
    authors = ["Ann Adams", "Bob Brown"]
    papers = [{"paper_id": pid, "authors": authors} for pid in ("a", "b", "c")]
    rows = {"a": {"generated_text": "A. Adams; Xavier Xu; Brown"}, "b": {"generated_text": "Ann Adams; Xavier Xu"},
            "c": {"generated_text": "A. Adams; Yara Yo; Brown"}}                  # a and c each hold one weak name
    selected, counts = e6.select_mixed(papers, rows, None)
    assert counts["n_mixed"] == 3 and counts["n_weak"] == 2 and counts["n_unlabelled"] == 0
    selected, counts = e6.select_mixed(papers, rows, 1)
    assert [p["paper_id"] for p, *_ in selected] == ["b"] and counts["n_mixed"] == 3 and counts["n_weak"] == 0


def test_the_lens_check_counts_names_whose_first_token_was_not_the_top_1():
    """The answers were greedy: at the last layer, the lens rank of a name's first token at "before" is 1 unless the
    positions slipped, the row was re-tokenised or a near-tie flipped. Counted overall, per kind and in retokenised rows."""
    table = pd.DataFrame({"kind": [TRUE, MADE_UP, MADE_UP, REPEAT, TRUE], "retokenised": [0, 0, 1, 0, 1]})
    rank = torch.tensor([[7, 1], [3, 2], [1, 5], [9, 1], [2, 1]], dtype=torch.int32)   # [names, layers]: the last layer counts
    counts = e6.lens_counts(table, {"lens_rank": rank})
    assert counts == {"n_lens_not_top1": 2, "n_lens_not_top1_by_kind": {TRUE: 0, MADE_UP: 2, REPEAT: 0, "split_half": 0},
                      "n_lens_not_top1_retokenised": 1}
    assert e6.lens_counts(table.iloc[:0], {"lens_rank": torch.empty(0)})["n_lens_not_top1"] == 0
