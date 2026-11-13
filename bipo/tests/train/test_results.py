"""The train run's record: the README names every file and column; the loaders refuse a run of another step, a run not
complete, and an epoch the run did not save."""

import pytest
from shared_core.common.runs import UpstreamError, new_run_dir, write_run_card

from bipo.train.results import (EPOCH_COLUMNS, STEP_COLUMNS, complete_run_dir, load_vector, run_readme, vector_file)


def test_readme_names_every_column():
    text = run_readme({"run_id": "r", "status": "complete", "settings": {"layer": 24, "version": "rewritten"},
                       "inputs": [{"file": "bipo/data/inputs/p.jsonl", "sha256": "ab" * 32}], "best_epoch": 3})
    assert all(f"| {c} |" in text for c in (*STEP_COLUMNS, *EPOCH_COLUMNS))
    assert "best epoch by eval loss: 3" in text and "layer 24" in text


def test_loaders_refuse_what_they_cannot_read(data_root):
    with pytest.raises(UpstreamError, match="not a run of the train step"):
        complete_run_dir("pairs/x")
    d = new_run_dir("train", "qwen3-32b", "t-L1")
    write_run_card(d, status="started", settings={})
    with pytest.raises(UpstreamError, match="no complete"):
        complete_run_dir(f"train/{d.name}")
    write_run_card(d, status="complete")
    with pytest.raises(UpstreamError, match="no vector of epoch 2"):
        load_vector(f"train/{d.name}", 2)
    assert vector_file(d, 2).name == "vector_ep2.pt"
