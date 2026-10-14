"""Shared test setup (the package ``elm`` is installed with ``pip install -e . --no-deps``).

* ``tokenizer``: the Qwen/Qwen3-8B tokenizer (optional)
* ``tiny_model``: a tiny random model with the Qwen3 architecture (CPU)
* ``tmp_dir``: a temporary folder INSIDE the project (tests/), removed after the test
* ``polite_session``: a factory of ``common.polite_http.Session`` over a fake HTTP layer and a fake clock
"""

import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The tokenizer is downloaded once (about 15 MB) into a cache INSIDE the
# project (.cache/, git-ignored), so the tests never write outside the folder.
HF_CACHE = ROOT / ".cache" / "huggingface"


def _load_tokenizer():
    """Qwen/Qwen3-8B tokenizer, or None if transformers / jinja2 / network is missing."""
    os.environ.setdefault("HF_HOME", str(HF_CACHE))  # must be set before the import
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    try:
        import jinja2  # noqa: F401  (apply_chat_template needs it)
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=HF_CACHE / "hub")
    except Exception:  # noqa: BLE001 - offline or slow network
        return None


@pytest.fixture(scope="session")
def tokenizer():
    tok = _load_tokenizer()
    if tok is None:
        pytest.skip("optional test: needs `pip install transformers jinja2` and network "
                    "to fetch the Qwen/Qwen3-8B tokenizer")
    return tok


# ── a tiny random model with the Qwen3 architecture (CPU) ───────────────────

TINY_LAYERS, TINY_HIDDEN = 3, 32


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    """3 layers, 32 dimensions, random weights, real Qwen3 tokenizer. Needs torch."""
    torch = pytest.importorskip("torch", reason="optional: pip install torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=TINY_HIDDEN, intermediate_size=64,
        num_hidden_layers=TINY_LAYERS, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture()
def tmp_dir(request):
    """A temporary folder next to the test file (inside the project), removed after the test."""
    with tempfile.TemporaryDirectory(dir=request.path.parent, prefix=".tmp_") as d:
        yield Path(d)


# ── a polite HTTP session without network and without sleeping ───────────────

class FakeResponse:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        if self._data is None:
            raise ValueError("no body")
        return self._data


class FakeHttp:
    """Stands in for requests.Session: ``handler(method, url, params, json) -> (status, data)``;
    ``calls`` records every request as ``(method, url, params, json)``."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def request(self, method, url, params=None, json=None, **kw):
        self.calls.append((method, url, params, json))
        return FakeResponse(*self.handler(method, url, params, json))


class FakeClock:
    """``clock()`` is the fake time; ``sleep(s)`` records the wait in ``sleeps`` and advances the time."""

    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


@pytest.fixture()
def polite_session():
    """``polite_session(handler, **session_kwargs) -> Session`` with ``session.http.calls`` (the requests
    made) and ``session.clock.sleeps`` (the waits); nothing touches the network or really sleeps."""
    from elm.common.polite_http import Session

    def make(handler, **kw):
        clock = FakeClock()
        return Session(sleep=clock.sleep, clock=clock, http=FakeHttp(handler), **kw)
    return make


# ── real papers from data/prepared (Step 0 output) ──────────────────────────

def prepared_papers_exist() -> bool:
    from elm.authorship.papers import PAPERS_FILE
    from elm.common.config import prepared_dir
    return (prepared_dir() / PAPERS_FILE).exists()


@pytest.fixture(scope="session")
def papers():
    """Three real candidate papers with 2-4 authors (skips if data/prepared/ is empty)."""
    if not prepared_papers_exist():
        pytest.skip("data/prepared is empty: run scripts/prepare/build_questions.py first")
    from elm.authorship.papers import load_candidate_papers
    return [p for p in load_candidate_papers() if 2 <= len(p["authors"]) <= 4][:3]
