"""Shared test setup (the package ``elm`` is installed with ``pip install -e . --no-deps``).

* ``tokenizer``: the Qwen/Qwen3-8B tokenizer (optional)
* ``tiny_model``: a tiny random model with the Qwen3 architecture (CPU)
* ``tmp_dir``: a temporary folder INSIDE the project (tests/), removed after the test
* ``polite_session``: a factory of ``common.polite_http.Session`` over a fake HTTP layer and a fake clock
* ``test_data_root`` (autouse, every test): $ELM_DATA_ROOT points at a throwaway data root for the whole session
  (tests/.tmp_data_*/, removed at the end), so a stage called without ``run_dir`` writes its run, its claim and
  INDEX.md there and never under the real data/. Its data/prepared/ and data/external/ link entry by entry to
  the real files (read only by data.md), so the toy builders see the real papers; runs/, splits/ and cache/ start
  empty. A test marked ``@pytest.mark.real_data`` reads the real data/ instead (the byte-for-byte rebuilds of
  finished runs and of the prepared files, the layout checks); such a test may not write there, and the session
  fails at its end when the real data/runs/ gained an empty folder (``pytest_sessionfinish``).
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


# ── the data root of the tests: never the real data/ unless a test says so ─────

REAL_DATA_MARK = "real_data"                 # @pytest.mark.real_data: this test reads the real data/ (writes nothing)
LINKED_DATA_FOLDERS = ("prepared", "external")   # read-only inputs (data.md), linked into the throwaway root
EMPTY_DATA_FOLDERS = ("runs", "splits", "cache")  # what the stages write: starts empty


def _link_entries(real: Path, copy: Path) -> None:
    """``copy`` with one symbolic link per entry of ``real`` (a new file lands in ``copy``, never in ``real``)."""
    copy.mkdir(parents=True)
    if real.is_dir():
        for entry in sorted(real.iterdir()):
            (copy / entry.name).symlink_to(entry)


@pytest.fixture(scope="session", autouse=True)
def test_data_root():
    """$ELM_DATA_ROOT for the session: tests/.tmp_data_*/, whose data/prepared and data/external link to the real
    files and whose data/runs, splits and cache start empty. Set here, at session scope, so fixtures of every
    scope see it; the per-test fixture below lifts it for a test marked ``real_data``."""
    from elm.common.config import DATA_ROOT_ENV
    before = os.environ.get(DATA_ROOT_ENV)
    with tempfile.TemporaryDirectory(dir=ROOT / "tests", prefix=".tmp_data_") as d:
        root = Path(d).resolve()
        for folder in LINKED_DATA_FOLDERS:
            _link_entries(ROOT / "data" / folder, root / "data" / folder)
        for folder in EMPTY_DATA_FOLDERS:
            (root / "data" / folder).mkdir(parents=True)
        os.environ[DATA_ROOT_ENV] = str(root)
        try:
            yield root
        finally:
            if before is None:
                os.environ.pop(DATA_ROOT_ENV, None)
            else:
                os.environ[DATA_ROOT_ENV] = before


@pytest.fixture(autouse=True)
def data_root_of_this_test(request, test_data_root, monkeypatch):
    """A test marked ``real_data`` reads the real data/ (the project's own folder: $ELM_DATA_ROOT unset for its
    duration); every other test keeps the throwaway root of ``test_data_root``."""
    from elm.common.config import DATA_ROOT_ENV, data_root
    if request.node.get_closest_marker(REAL_DATA_MARK):
        monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
        assert data_root() == ROOT
    else:
        assert data_root() == test_data_root


def _empty_run_folders(data: Path) -> set[str]:
    runs = data / "runs"
    return {p.relative_to(runs).as_posix() for p in runs.rglob("*") if p.is_dir() and not any(p.iterdir())} if runs.is_dir() else set()


def pytest_sessionstart(session):
    session.config._elm_empty_runs_before = _empty_run_folders(ROOT / "data")   # noqa: SLF001 - this file's own note


def pytest_sessionfinish(session, exitstatus):
    """The suite leaves no run folder under the real data/runs/: a stage called without ``run_dir`` creates its
    folder before it checks its inputs, so an empty folder there means a test ran against the real data root
    (2026-10-15: three empty steer folders made by the steer refusal tests). The session then fails."""
    before = getattr(session.config, "_elm_empty_runs_before", set())
    new = sorted(_empty_run_folders(ROOT / "data") - before)
    if new:
        session.exitstatus = 1
        print(f"\nERROR: the tests left empty folders under the real data/runs/: {', '.join(new)}. "
              f"A test wrote to the real data root; see tests/conftest.py (test_data_root, @pytest.mark.{REAL_DATA_MARK}).")


def pytest_configure(config):
    config.addinivalue_line("markers", f"{REAL_DATA_MARK}: the test reads the real data/ (a byte-for-byte rebuild of "
                                       "a finished run or of the prepared files, a layout check) and writes nothing there")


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
