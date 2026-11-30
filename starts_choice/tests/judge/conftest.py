"""What the judge step's test files share: the experiment file a test writes."""

import json

import pytest

from fakes import JUDGE


@pytest.fixture
def judge_exp(tmp_path):
    def write(name="judge_j.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**JUDGE, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write
