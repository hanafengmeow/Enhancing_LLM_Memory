"""experimental's test setup: ``import experimental`` comes from experimental/src/experimental/ (structure.md section
6). Tests here read the real copied inputs (experimental/data/inputs/) and write nothing."""

import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1]                 # experimental/
EXPERIMENT = "experimental"

sys.path.insert(0, str(FOLDER / "src"))
if getattr(sys.modules.get(EXPERIMENT), "__file__", "") is None:
    del sys.modules[EXPERIMENT]


@pytest.fixture(autouse=True)
def use_the_experiment(monkeypatch):
    from shared_core.common import config
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(FOLDER))
    monkeypatch.setenv(config.EXPERIMENT_ENV, EXPERIMENT)
