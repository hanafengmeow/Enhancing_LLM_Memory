"""What the select tests share: the fixtures on select_world.py's made-up world (its data in the test's data root, the
scores handed to the select step through its seam ``pipeline.scores_of``, the experiment file a test writes)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))          # select_world.py, as tests/conftest.py does for fakes.py

from select_world import MODEL, SELECT, fake_binding, fake_scores, write_inputs, write_pool  # noqa: E402


@pytest.fixture
def world(data_root):
    """The WORLD inputs and a K-8 pool of MODEL in the test's data root; returns the pool's refs."""
    write_inputs(data_root)
    return write_pool(MODEL, 8)


@pytest.fixture
def select_exp(tmp_path):
    """``write(name="select_t.yaml", drop=(), **change)``: a select experiment file (SELECT with ``change``, without the
    keys of ``drop``); its path."""
    def write(name="select_t.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**SELECT, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


@pytest.fixture
def use_scores(monkeypatch):
    """``use(**fake_scores args)``: ``pipeline.scores_of`` returns those scores for any reference; returns them."""
    from starts_choice.select import pipeline

    def use(pool_ref, **kw):
        got = fake_scores(pool_ref, **kw)
        monkeypatch.setattr(pipeline, "scores_of", lambda ref, shards: got)
        return got
    return use


@pytest.fixture(autouse=True)
def binding(monkeypatch):
    """The pool is bound through ``pipeline.bind_people_pool``; here select_world.fake_binding, whose calls are kept."""
    from starts_choice.select import pipeline
    calls = []

    def bind(*args):
        calls.append(args)
        return fake_binding(*args)
    monkeypatch.setattr(pipeline, "bind_people_pool", bind)
    return calls
