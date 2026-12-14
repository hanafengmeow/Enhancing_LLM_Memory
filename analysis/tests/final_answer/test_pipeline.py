"""pipeline.py: the export writes the batches of the replies in scope and no run folder; the import writes the run
from the readers' labels; an export or labels that do not fit the experiment file are refused before a run exists."""

import json

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError, read_run_card

from analysis.final_answer import pipeline
from analysis.final_answer.batches import LabelError
from analysis.final_answer.results import LABEL_COLUMNS, load_labels, run_of_tag

from .conftest import EXP, GOOD, IN_SCOPE, REPLIES


def _runs(starts):
    return sorted(p.name for p in (starts.root / "analysis" / "data" / "runs").glob("final_answer/*"))


@pytest.mark.parametrize("change", [{"batch_size": 0}, {"batch_size": None}, {"extra": 1}, {"step": "score"}, {"shards": 0},
                                    {"read_shards": [9]}, {"folder": "analysis"}, {"model": "no-such-model"}, {"inputs": []}])
def test_a_wrong_experiment_file_is_refused(make_exp, change):
    assert pipeline.load_final_answer_experiment(make_exp())["batch_size"] == 2
    with pytest.raises(ConfigError):
        pipeline.load_final_answer_experiment(make_exp(**change))


def test_export_then_labels_make_the_run(starts, make_exp, write_labels, capsys):
    choose = starts.choose("n", 3, REPLIES, "people", "people/x")
    exp = make_exp()
    folder = pipeline.run_export(exp)
    assert folder == starts.root / "analysis" / "data" / "cache" / "final_answer" / "qwen3-32b_t" and _runs(starts) == []
    said = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (said["replies"], said["in_scope"], said["batches"]) == (12, 5, 3)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert [(i["paper_id"], i["order"]) for i in manifest["items"]] == IN_SCOPE and manifest["about"]["choose_runs"] == choose
    with pytest.raises(ConfigError, match="already holds an export; a new export needs a new tag"):
        pipeline.run_export(exp)
    with pytest.raises(LabelError, match="labels_000.jsonl is missing"):                 # the readers have not written yet
        pipeline.run_labels(exp)
    assert _runs(starts) == []
    write_labels(folder, GOOD)
    run = pipeline.run_labels(exp)
    assert run == run_of_tag("t", "qwen3-32b") and sorted(p.name for p in run.iterdir()) == ["README.md", "labels.jsonl", "readers.jsonl", "run.json"]
    got = load_labels(run)
    assert list(got["labels"]) == IN_SCOPE and got["labels"][("p5", 0)]["final"] == 1 and got["labels"][("p5", 0)]["cut_before_final"]
    assert all(list(r) == list(LABEL_COLUMNS) for r in got["labels"].values())
    card = read_run_card(run)
    assert card["status"] == "complete" and card["upstream_runs"] == choose and card["written"] == {"labels": 5}
    assert card["label_counts"] == {"a paragraph": 3, "none": 2, "cut_before_final": 1}
    s = card["settings"]
    assert (s["model"], s["choose_tag"], s["shards"], s["read_shards"], s["replies"], s["batches"]) == ("qwen3-32b", "n", 3, "all", 12, 3)
    assert s["instructions"] == "analysis/config/prompts/final_answer_readers.txt" and s["papers_sha256"] == starts.sha
    readme = (run / "README.md").read_text()
    assert "read by a reader: 5 in 3 batch(es) of up to 2" in readme and "replies of those runs: 12" in readme
    assert [json.loads(line) for line in (run / "readers.jsonl").read_text().splitlines()] == GOOD
    before = (run / "run.json").read_text()
    assert pipeline.run_labels(exp) == run and (run / "run.json").read_text() == before     # the same command again: nothing


def test_an_export_of_other_settings_is_refused_before_a_run_exists(starts, make_exp, write_labels):
    starts.choose("n", 3, REPLIES, "people", "people/x")
    folder = pipeline.run_export(make_exp())
    write_labels(folder, GOOD)
    for change, message in (({"batch_size": 3}, "batch_size"), ({"read_shards": [1, 2, 3]}, "read_shards")):
        with pytest.raises(LabelError, match=f"exported with other settings .*{message}"):
            pipeline.run_labels(make_exp(**change))
    with pytest.raises(ConfigError, match="holds no export: run the export first"):
        pipeline.run_labels(make_exp(tag="never-exported"))
    assert _runs(starts) == []


def test_the_export_refuses_runs_that_do_not_fit(starts, make_exp):
    starts.choose("n", 3, REPLIES, "people", "people/x", skip=(2,))
    with pytest.raises(UpstreamError, match="shard 2 of 3 is missing"):
        pipeline.run_export(make_exp())
    starts.choose("l", 3, REPLIES, "lists", "lists/x")
    with pytest.raises(UpstreamError, match="ask about a lists run, a people run's options are read here"):
        pipeline.run_export(make_exp(choose_tag="l"))
    assert not (starts.root / "analysis" / "data" / "cache").exists()
    folder = pipeline.run_export(make_exp(read_shards=[1, 3], tag="partial"))              # the named shards: p1, p3, p4, p6
    assert [i["paper_id"] for i in json.loads((folder / "manifest.json").read_text())["items"]] == ["p1", "p3"]
