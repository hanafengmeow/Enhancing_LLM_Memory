"""The short GPU check (scripts/cluster/check_gpu.py): model names are keys of config/models.yaml (a Hugging Face id
is refused before anything is imported or loaded), the default is base.yaml model.default, and the check prints the
model identity and one answer (the tiny model stands in for the loaded weights)."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def check_gpu():
    spec = importlib.util.spec_from_file_location("check_gpu", ROOT / "scripts" / "cluster" / "check_gpu.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_hugging_face_id_is_refused(check_gpu, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_gpu.py", "Qwen/Qwen3-32B"])
    with pytest.raises(SystemExit, match="unknown model 'Qwen/Qwen3-32B': use a key of config/models.yaml"):
        check_gpu.main()


def test_the_default_model_is_loaded_and_answers(check_gpu, monkeypatch, tiny_model, tokenizer, capsys):
    import elm.llm.loading
    from elm.common.config import model_spec
    loaded = []
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: loaded.append(hf_id) or (tiny_model, tokenizer))
    monkeypatch.setattr(sys, "argv", ["check_gpu.py"])
    check_gpu.main()
    log = capsys.readouterr().out
    assert loaded == [model_spec()["hf_id"]] and f"loaded {model_spec()['name']} ({loaded[0]})" in log
    assert "model identity: {'model_revision': None" in log and "answer: '" in log      # the tiny model: built in memory
