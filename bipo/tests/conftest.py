"""bipo's test setup: ``import bipo`` must come from bipo/src/bipo/ (structure.md section 6), the Qwen3 tokenizer and a
tiny random Qwen3 model (as core/tests/conftest.py), and a throwaway data root ($CORE_DATA_ROOT = bipo/tests/.tmp_data_*/
bipo/) holding small pairs files in data/inputs/, so no test writes under bipo/data/."""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"          # a test that forgot its tiny model fails at once instead of downloading 65 GB

FOLDER = Path(__file__).resolve().parents[1]                 # bipo/
REPO = FOLDER.parent
HF_CACHE = REPO / ".cache" / "huggingface"
EXPERIMENT = "bipo"

sys.path.insert(0, str(FOLDER / "src"))
if getattr(sys.modules.get(EXPERIMENT), "__file__", "") is None:
    del sys.modules[EXPERIMENT]


@pytest.fixture(scope="session", autouse=True)
def package_comes_from_its_folder():
    import bipo
    assert Path(bipo.__file__).resolve().parent == FOLDER / "src" / "bipo", \
        "install it: .venv/bin/python -m pip install -e bipo --no-deps"


@pytest.fixture(scope="session")
def tokenizer():
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=HF_CACHE / "hub")
    except Exception:  # noqa: BLE001
        pytest.skip("optional test: needs transformers, jinja2 and the Qwen/Qwen3-8B tokenizer")


def _tiny_model(tokenizer, dtype=None):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    return model.to(dtype) if dtype is not None else model


@pytest.fixture
def tiny_model(tokenizer):
    """A fresh tiny model per test (a test may attach hooks or train)."""
    pytest.importorskip("torch")
    return _tiny_model(tokenizer)


@pytest.fixture
def make_model(tokenizer):
    """``make(dtype)``: a fresh tiny model in another dtype (float64 for the finite differences)."""
    pytest.importorskip("torch")
    return lambda dtype=None: _tiny_model(tokenizer, dtype)


def _pair_row(i: int, group: str = "known", part: str = "build", **change) -> dict:
    """One row of a CAA-2 pairs file with the columns bipo reads (pairs.COLUMNS)."""
    x = ("<|im_start|>system\nYou are a knowledgeable assistant.<|im_end|>\n<|im_start|>user\nWho are the authors of "
         f"paper {i}?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return {"paper_id": f"p{i}", "part": part, "group": group, "x_text": x, "authors": ["Ann Lee", "Bo Park"],
            "block_id": i, "citation_bin": "0-2",
            "y_plus": f"Ann Lee{i}; B. Park", "y_minus": f"Carl Diaz{i}; Dora Evans",
            "y_plus_rewritten": f"A. Lee{i}; B. Park", "y_minus_rewritten": f"C. Diaz{i}; D. Evans", **change}


def _write_pairs(file: Path, rows: list[dict]) -> Path:
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return file


@pytest.fixture
def pair_row():
    """``row(i, group="known", part="build", **change)``: one pairs-file row (pairs.COLUMNS)."""
    return _pair_row


@pytest.fixture
def write_pairs():
    """``write(file, rows)``: a pairs file."""
    return _write_pairs


@pytest.fixture
def data_root(tmp_path_factory):
    """A throwaway bipo/ with data/inputs/pairs_build.jsonl (6 known + 1 notsure pairs) and pairs_tune.jsonl (3 known) and
    pairs_tune_all.jsonl (the 3 known and 2 unknown: the tune step's papers), pairs_test.jsonl (3 known and 2 unknown of
    the test part), pairs_test_some.jsonl (2 of them) and split.csv (the split's table of all of these)."""
    with tempfile.TemporaryDirectory(dir=FOLDER / "tests", prefix=".tmp_data_") as d:
        root = Path(d).resolve() / EXPERIMENT
        inputs = root / "data" / "inputs"
        inputs.mkdir(parents=True)
        _write_pairs(inputs / "pairs_build.jsonl", [_pair_row(i) for i in range(6)] + [_pair_row(9, group="notsure")])
        _write_pairs(inputs / "pairs_tune.jsonl", [_pair_row(i, part="tune") for i in range(20, 23)])
        tune_all = [_pair_row(i, part="tune") for i in range(20, 23)] + [_pair_row(i, part="tune", group="unknown") for i in range(30, 32)]
        test_all = [_pair_row(i, part="test") for i in range(40, 43)] + [_pair_row(i, part="test", group="unknown") for i in range(50, 52)]
        _write_pairs(inputs / "pairs_tune_all.jsonl", tune_all)
        _write_pairs(inputs / "pairs_test.jsonl", test_all)                    # every test paper of the split below
        _write_pairs(inputs / "pairs_test_some.jsonl", test_all[:2])           # a part of the test part
        build = [_pair_row(i) for i in range(6)] + [_pair_row(9, group="notsure")]
        (inputs / "split.csv").write_text("paper_id,citation_bin,group,block_id,part\n" + "".join(
            f"{r['paper_id']},{r['citation_bin']},{r['group']},{r['block_id']},{r['part']}\n" for r in build + tune_all + test_all),
            encoding="utf-8")
        yield root


@pytest.fixture(autouse=True)
def use_data_root(request, monkeypatch):
    """$CORE_DATA_ROOT and $CORE_EXPERIMENT point at the throwaway root for one test only."""
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)
    if "data_root" in request.fixturenames:
        monkeypatch.setenv(DATA_ROOT_ENV, str(request.getfixturevalue("data_root")))
