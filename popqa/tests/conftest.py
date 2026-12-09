"""popqa's test setup: ``import popqa`` must come from popqa/src/popqa/ (structure.md section 6); the Qwen3 tokenizer
and a tiny random Qwen3 model (no GPU); a throwaway data root per test ($CORE_DATA_ROOT = <tmp>/popqa), so no test
writes popqa/data/; and ``real_inputs``, the copied input files themselves (read only), so the reader is tested on the
exact bytes the GPU runs will read."""

import os
import shutil
import sys
from pathlib import Path

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"          # a test that forgot its tiny model fails at once instead of downloading 65 GB

FOLDER = Path(__file__).resolve().parents[1]                 # popqa/
EXPERIMENT = "popqa"
REAL_INPUTS = FOLDER / "data" / "inputs"

sys.path.insert(0, str(FOLDER / "src"))
if getattr(sys.modules.get(EXPERIMENT), "__file__", "") is None:
    del sys.modules[EXPERIMENT]


@pytest.fixture(scope="session", autouse=True)
def package_comes_from_its_folder():
    import popqa
    assert Path(popqa.__file__).resolve().parent == FOLDER / "src" / "popqa", \
        "install it: .venv/bin/python -m pip install -e popqa --no-deps"


def _cache() -> Path | None:
    """The Hugging Face cache holding the Qwen3-8B tokenizer: .cache/huggingface/hub of the repository or of a folder
    above it (a git worktree lies inside the main checkout, whose cache it uses)."""
    for root in (FOLDER.parent, *FOLDER.parent.parents):
        c = root / ".cache" / "huggingface" / "hub"
        if (c / "models--Qwen--Qwen3-8B").exists():
            return c
    return None


@pytest.fixture(scope="session")
def tokenizer():
    cache = _cache()
    if cache is None:
        pytest.skip("optional test: needs the Qwen/Qwen3-8B tokenizer in a .cache/huggingface/hub at or above the repository")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=cache)
    except Exception:  # noqa: BLE001
        pytest.skip("optional test: needs transformers, jinja2 and the Qwen/Qwen3-8B tokenizer")


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    """A tiny random Qwen3 model (2 layers), in eval mode; no test changes it."""
    torch = pytest.importorskip("torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def _use_root(monkeypatch, root: Path) -> Path:
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)
    return root


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """$CORE_DATA_ROOT and $CORE_EXPERIMENT point at a throwaway popqa/ for one test only."""
    return _use_root(monkeypatch, tmp_path / EXPERIMENT)


@pytest.fixture(scope="session")
def real_inputs() -> Path:
    """popqa/data/inputs/, the copied files the runs read (never written by a test)."""
    return REAL_INPUTS


@pytest.fixture
def inputs_copy(tmp_path):
    """``copy()``: a fresh copy of the real input folder under the test's tmp folder, for tests that break a file."""
    def copy() -> Path:
        dst = tmp_path / "inputs_copy"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(REAL_INPUTS, dst)
        return dst
    return copy


@pytest.fixture
def inputs(data_root) -> Path:
    """The real input files copied into the test's data root (data/inputs/), as a run reads them; returns the root."""
    shutil.copytree(REAL_INPUTS, data_root / "data" / "inputs")
    return data_root


def _exp_file(folder: Path, name: str, settings: dict) -> Path:
    import json
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / name
    f.write_text(json.dumps(settings), encoding="utf-8")        # JSON is YAML
    return f


@pytest.fixture
def exp_file(tmp_path):
    """``write(name, settings)``: an experiment file in the test's tmp folder; its path."""
    return lambda name, settings: _exp_file(tmp_path / "exp", name, settings)
