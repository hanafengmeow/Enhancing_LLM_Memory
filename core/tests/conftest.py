"""Shared test setup of the core (copied from tests/conftest.py: the tokenizer, the tiny random Qwen3 model, tmp_dir,
three real papers), with the core's own throwaway data root: $CORE_DATA_ROOT and $CORE_EXPERIMENT point at
core/tests/.tmp_data_*/<experiment>/ during each core test (and only then), so no test writes under an experiment's
real data/."""

import os
import tempfile
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1]
REPO = CORE.parent
HF_CACHE = REPO / ".cache" / "huggingface"          # the same tokenizer cache as the root tests
TEST_EXPERIMENT = "core_test_experiment"
REAL_DATA_MARK = "real_data"


def _load_tokenizer():
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    try:
        import jinja2  # noqa: F401
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=HF_CACHE / "hub")
    except Exception:  # noqa: BLE001
        return None


@pytest.fixture(scope="session")
def tokenizer():
    tok = _load_tokenizer()
    if tok is None:
        pytest.skip("optional test: needs transformers, jinja2 and the Qwen/Qwen3-8B tokenizer")
    return tok


TINY_LAYERS, TINY_HIDDEN = 3, 32


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    torch = pytest.importorskip("torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=TINY_HIDDEN, intermediate_size=64,
        num_hidden_layers=TINY_LAYERS, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=2048, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture()
def tmp_dir(request):
    with tempfile.TemporaryDirectory(dir=request.path.parent, prefix=".tmp_") as d:
        yield Path(d)


@pytest.fixture(scope="session")
def core_tmp_root():
    """The session's throwaway data root, core/tests/.tmp_data_*/<TEST_EXPERIMENT>, with its data/runs/."""
    with tempfile.TemporaryDirectory(dir=CORE / "tests", prefix=".tmp_data_") as d:
        root = Path(d).resolve() / TEST_EXPERIMENT
        (root / "data" / "runs").mkdir(parents=True)
        yield root


@pytest.fixture(autouse=True)
def core_data_root(core_tmp_root, monkeypatch):
    """$CORE_DATA_ROOT = the throwaway root and $CORE_EXPERIMENT = TEST_EXPERIMENT for each core test only (monkeypatch
    restores both after it), so no later test of the session, nor its subprocesses, inherits them: a push_results run
    under a leaked root would act on the checkout the tests run from (review of 2026-10-28)."""
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(DATA_ROOT_ENV, str(core_tmp_root))
    monkeypatch.setenv(EXPERIMENT_ENV, TEST_EXPERIMENT)
    return core_tmp_root


@pytest.fixture(autouse=True)
def registered_test_experiment(monkeypatch):
    """The test experiment counts as registered (experiments.txt lists only real folders)."""
    from shared_core.common import config
    real = config.registered_experiments
    monkeypatch.setattr(config, "registered_experiments", lambda: {**real(), TEST_EXPERIMENT: "the core's tests"})


@pytest.fixture(scope="session")
def papers():
    """Three real papers with 2-4 authors, from the core's copy of papers_9108.csv."""
    from shared_core.authorship.papers import load_papers
    return [p for p in load_papers(CORE / "data" / "inputs" / "papers_9108.csv") if 2 <= len(p["authors"]) <= 4][:3]


def pytest_configure(config):
    config.addinivalue_line("markers", f"{REAL_DATA_MARK}: reads the real files (copied from the root tests)")
