"""The analysis run end to end on toy filter runs written to a temporary folder: every entry written with its
examples, README and run.json (the runs read, every file's sha256); the refusals (an unfinished run without
allow_partial, not a measure run, another papers file, an unknown key or entry); and the skips of a missing input
(no multiple choice, no noise file, a broken multiple-choice file, a compare run of another model), never a crash."""

import json

import pandas as pd
import pytest

from elm.common.config import ConfigError
from elm.common.runs import UpstreamError, read_run_card
from elm.stages.analysis import pipeline
from elm.stages.analysis.results import E7_FIGURES, EXAMPLES_FILE, FILTER_ENTRIES, RECALL, VECTORS_ENTRIES, entry_file, load_entry
from elm.stages.filter.results import MC_FILE, OPEN_FILE

from .conftest import open_row, toy_files, toy_papers, write_run
from .test_direction_cosines import recall_states_run, toy_diffs
from .test_vector_states import vectors_run


def load_skipped(run) -> dict:
    """``{entry: why it was skipped}`` of an analysis run, as run.json records it."""
    return dict((read_run_card(run) or {}).get("skipped") or {})


def _run(tmp_dir, files=None, compare=True, vectors=True, **kw):
    flt = write_run(tmp_dir / "filter", toy_files() if files is None else files)
    if vectors:   # E4: a vectors run whose tune states are two toy known papers and one toy unknown; E7: its differences
        kw.setdefault("vectors_runs", [str(vectors_run(tmp_dir / "vectors", ["p_near", "p_refuse", "p_dflt1"],
                                                       ["known", "known", "unknown"], [1, 1, -1], diffs=toy_diffs()))])
        kw.setdefault("recall_states_run", str(recall_states_run(tmp_dir / "recall")))   # E7: a finished E6 run's states
    cmp_ = write_run(tmp_dir / "compare", {OPEN_FILE: [{"paper_id": "p_refuse", "generated_text": "C. Wu; D. Park; E. Lee"}]},
                     model="qwen/qwen3-32b", mode=None) if compare else None
    kw.setdefault("run_dir", tmp_dir / "out")
    return pipeline.run_analysis(filter_run=str(flt), compare_run=str(cmp_) if cmp_ else None, papers=toy_papers(), **kw)


def test_every_entry_is_written(tmp_dir):
    out = _run(tmp_dir)
    assert load_skipped(out) == {}
    for e in FILTER_ENTRIES:
        assert load_entry(out, e) is not None, e
    assert (out / entry_file("B4", "positions")).exists()
    card = json.loads((out / "run.json").read_text())
    assert card["status"] == "complete" and card["partial"] is None and card["entries_done"] == list(FILTER_ENTRIES)
    assert {"papers", "open", "mc", "noise", "compare_open"} <= set(card["inputs"])
    assert all(any(k.startswith(p) for k in card["inputs"]) for p in ("states:", "diffs:", "recall_states:", "recall_names:"))
    assert all(len(v["sha256"]) == 64 for v in card["inputs"].values())
    assert len(card["upstream_runs"]) == 4 and card["checks"]["open_answers"]["n_rescore_mismatch"] == 0
    assert (out / entry_file("E7", RECALL)).exists() and card["settings"]["recall_states_run"].endswith("recall")
    assert all((out / "figures" / f).exists() for f in E7_FIGURES.values())      # drawn by write_run from the written tables
    examples = (out / EXAMPLES_FILE).read_text()
    assert "## B3" in examples and "J. Smith (true: A. Smith)" in examples and "Title of p_near" in examples
    assert "## C1" not in examples                           # the C entries show no examples
    readme = (out / "README.md").read_text()
    assert "## D4" in readme and "partial:" not in readme


def test_missing_inputs_skip_entries_not_the_run(tmp_dir):
    out = _run(tmp_dir, files=toy_files(noise=False, mc=False), compare=False, vectors=False)
    skipped = load_skipped(out)
    assert set(skipped) == {"A2", "C3", "D1", "D2", "D3", "D4", "E4", "E7"}
    assert "no vectors run named" in skipped["E7"]
    assert "no compare_run named" in skipped["A2"] and "open_results_noise.jsonl" in skipped["C3"]
    assert "mc_results.jsonl" in skipped["D1"]
    assert load_entry(out, "A1") is not None and load_entry(out, "D1") is None
    assert "## Skipped entries" in (out / "README.md").read_text()


def test_an_order_written_twice_skips_the_multiple_choice(tmp_dir):
    files = toy_files()
    files[MC_FILE] = files[MC_FILE] + files[MC_FILE][:1]
    skipped = load_skipped(_run(tmp_dir, files=files))
    assert "repeat an order" in skipped["D1"] and "D2" in skipped and "A1" not in skipped


def test_duplicate_open_rows_count_a_paper_once(tmp_dir):
    files = toy_files()
    files[OPEN_FILE] = files[OPEN_FILE] + [open_row("p_near", text="A. Smith; B. Jones")]   # a re-run: the last row wins
    a1 = load_entry(_run(tmp_dir, files=files), "A1")
    assert a1[a1["bin"] == "all"]["n"].iloc[0] == 8
    assert a1[a1["bin"] == "0-2"]["r2_share"].iloc[0] == pytest.approx(1 / 3)


def test_an_empty_or_null_answer_is_read(tmp_dir):
    files = toy_files()
    files[OPEN_FILE] = [dict(r, generated_text=None) if r["paper_id"] == "p_empty" else r for r in files[OPEN_FILE]]
    b1 = load_entry(_run(tmp_dir, files=files), "B1")
    assert b1[b1["bin"] == "3-4"]["empty_share"].iloc[0] == pytest.approx(1 / 3)


def test_a_compare_run_of_another_model_skips_a2(tmp_dir):
    flt = write_run(tmp_dir / "filter", toy_files())
    cmp_ = write_run(tmp_dir / "compare", {OPEN_FILE: []}, model="qwen/qwen3-8b", mode=None)
    out = pipeline.run_analysis(filter_run=str(flt), compare_run=str(cmp_), papers=toy_papers(), run_dir=tmp_dir / "out")
    assert "qwen3-8b" in load_skipped(out)["A2"]


def test_an_unfinished_run_is_refused_unless_partial(tmp_dir):
    files = toy_files()
    files[OPEN_FILE] = files[OPEN_FILE][:3]
    flt = write_run(tmp_dir / "filter", files, status="started")
    with pytest.raises(UpstreamError, match="allow_partial"):
        pipeline.run_analysis(filter_run=str(flt), papers=toy_papers(), run_dir=tmp_dir / "out")
    out = pipeline.run_analysis(filter_run=str(flt), papers=toy_papers(), run_dir=tmp_dir / "out2", allow_partial=True,
                                entries=["A1", "D1"])
    assert "partial: 3 papers" in (out / "README.md").read_text()
    card = json.loads((out / "run.json").read_text())
    assert card["partial"] == {"filter_status": "started", "n_papers": 3} and card["entries_done"] == ["A1", "D1"]


def test_runs_that_do_not_fit_are_refused(tmp_dir):
    old = write_run(tmp_dir / "old", toy_files(), mode=None)
    with pytest.raises(UpstreamError, match="not a measure run"):
        pipeline.run_analysis(filter_run=str(old), papers=toy_papers(), run_dir=tmp_dir / "o1")
    other = write_run(tmp_dir / "other", toy_files(), papers_sha256="0" * 64)
    with pytest.raises(UpstreamError, match="papers file"):
        pipeline.run_analysis(filter_run=str(other), papers=toy_papers(), run_dir=tmp_dir / "o2")
    with pytest.raises(UpstreamError, match="does not exist"):
        pipeline.run_analysis(filter_run=str(tmp_dir / "none"), papers=toy_papers(), run_dir=tmp_dir / "o3")
    with pytest.raises(ConfigError, match="filter run"):
        pipeline.run_analysis(papers=toy_papers(), run_dir=tmp_dir / "o4")


def test_entries_and_experiment_keys_are_checked(tmp_dir):
    assert pipeline.check_entries(["d4", "A1"]) == ["A1", "D4"]       # the plan's order
    with pytest.raises(ConfigError, match="E1"):
        pipeline.check_entries(["A1", "E1"])
    pipeline.check_experiment("config/experiments/analysis_v3_step1.yaml")
    bad = tmp_dir / "analysis_bad.yaml"
    bad.write_text("stage: analysis\ngrid: {entries: [A1], allow_partal: true}\n")
    with pytest.raises(ConfigError, match="allow_partal"):
        pipeline.check_experiment(bad)


def test_the_experiment_file_names_every_entry():
    from elm.common.config import load_experiment
    exp = load_experiment("config/experiments/analysis_v3_step1.yaml", "analysis")
    assert exp["grid"]["entries"] == [e for e in FILTER_ENTRIES if e not in VECTORS_ENTRIES] and exp["grid"]["allow_partial"] is False
    assert exp["filter_run"] == "filter/2026-10-15_qwen3-32b_v3-measure-a100" and exp["compare_run"] == "filter/2026-10-05_qwen3-32b_full"


def test_base_yaml_settings_are_complete():
    s = pipeline.analysis_settings()
    assert set(s) == set(pipeline.SETTING_KEYS)
    assert s["team_sizes"] == [[1, 1], [2, 3], [4, 8], [9, 20]]
    # the bins cover every team size of papers_9108.csv (1 to 20 authors) without a gap or an overlap
    covered = [n for low, high in s["team_sizes"] for n in range(low, high + 1)]
    assert covered == list(range(1, 21))


def test_team_size_bins_are_checked():
    pipeline.check_team_sizes([[1, 1], [2, 3], [5, 8]])            # a gap is allowed (C1 reports "other")
    for bad in ([[1, 3], [3, 8]], [[2, 3], [1, 1]], [[3, 2]], [[0, 1]], [[1, 2, 3]], [], "1-20", [[1, True]]):
        with pytest.raises(ConfigError, match="team_sizes"):
            pipeline.check_team_sizes(bad)


def test_rows_of_unknown_papers_only_skip_the_open_entries(tmp_dir):
    files = toy_files(noise=False, mc=False)
    files[OPEN_FILE] = [{**r, "paper_id": "not_a_paper_" + r["paper_id"]} for r in files[OPEN_FILE]]
    out = _run(tmp_dir, files=files, compare=False)
    skipped = load_skipped(out)
    assert set(skipped) == set(FILTER_ENTRIES) - {"E7"} and "belongs to a paper" in skipped["A1"]   # E7 reads no open answer
    card = json.loads((out / "run.json").read_text())
    assert card["checks"]["open_answers"]["n_without_paper"] == 8 and "belongs to a paper" in card["missing_inputs"]["open answers"]
    assert "(no paper shows it)" not in (out / EXAMPLES_FILE).read_text()   # no entry: no example section at all


def test_a_stored_count_from_another_scorer_is_counted_and_replaced(tmp_dir):
    """A row whose stored m, h, u say the model named both authors of p_near (R2) is counted in run.json and scored
    as the panel scores it (R1): the tables of the run use one scorer."""
    files = toy_files(noise=False, mc=False)
    files[OPEN_FILE] = [dict(r, m=2, h=0, u=0, hr2=0.0) if r["paper_id"] == "p_near" else r for r in files[OPEN_FILE]]
    out = _run(tmp_dir, files=files, compare=False)
    card = json.loads((out / "run.json").read_text())
    assert card["checks"]["open_answers"]["n_rescore_mismatch"] == 1
    a1 = load_entry(out, "A1")
    assert a1[a1["bin"] == "0-2"]["r2_share"].iloc[0] == 0 and a1[a1["bin"] == "0-2"]["r1_share"].iloc[0] == pytest.approx(1 / 3)


def test_the_table_columns_are_the_documented_ones(tmp_dir):
    from elm.stages.analysis.results import WRITTEN_COLUMNS
    out = _run(tmp_dir)
    for name, cols in WRITTEN_COLUMNS.items():
        if not name.startswith(("e5", "e6")):             # E5's and E6's files: runs of their own (test_steer_partial.py, recall_states/)
            assert tuple(pd.read_csv(out / name).columns) == cols, name


def test_e5_is_a_run_of_its_own(tmp_dir):
    """E5 reads a steer run: asked next to a filter run, or its options without a steer run, it is refused."""
    flt = write_run(tmp_dir / "filter", toy_files())
    with pytest.raises(ConfigError, match="run of its own"):
        pipeline.run_analysis(filter_run=str(flt), entries=["A1", "E5"], papers=toy_papers(), run_dir=tmp_dir / "o1")
    with pytest.raises(ConfigError, match="shards"):
        pipeline.run_analysis(filter_run=str(flt), shards=4, papers=toy_papers(), run_dir=tmp_dir / "o2")
    with pytest.raises(ConfigError, match="filter_run"):
        pipeline.run_analysis(filter_run=str(flt), steer_run="steer/x", shards=2, metrics=["m"], pool_layers=2, run_dir=tmp_dir / "o3")
