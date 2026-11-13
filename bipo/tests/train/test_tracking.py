"""The step and epoch rows: the csv record, the trim a resumed task makes (a torn last row too), W&B through a stand-in module (the arguments
mlflow's reading asks for), and the refusals (W&B asked for but missing, a key file missing)."""

import csv
import os
import types

import pytest
from shared_core.common.config import ConfigError

from bipo.train.tracking import Tracker, append_rows, check_wandb, keep_rows

WB = {"entity": "test-entity", "project": "bipo", "mode": "online", "key_file": None, "dir": None, "save_code": False,
      "git": False, "system_metrics": False, "console": False, "requirements": False, "metadata": False}


def fake_wandb():
    calls = {"init": None, "log": [], "finish": 0, "define": []}
    m = types.SimpleNamespace(
        init=lambda **kw: calls.__setitem__("init", kw),
        log=lambda data, step: calls["log"].append((step, data)),
        finish=lambda: calls.__setitem__("finish", calls["finish"] + 1),
        define_metric=lambda name, **kw: calls["define"].append((name, kw)),
        Settings=lambda **kw: kw)
    return m, calls


def read(file):
    with open(file, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_csv_rows_and_resume_trim(tmp_path):
    f = tmp_path / "steps.csv"
    append_rows(f, ["step", "loss"], [{"step": 1, "loss": 0.69}, {"step": 2, "loss": float("nan")}])
    append_rows(f, ["step", "loss"], [{"step": 3, "loss": 0.5}])
    assert read(f) == [{"step": "1", "loss": "0.69"}, {"step": "2", "loss": ""}, {"step": "3", "loss": "0.5"}]
    keep_rows(f, "step", 2)
    assert [r["step"] for r in read(f)] == ["1", "2"]


def test_resume_trim_drops_a_torn_last_row(tmp_path):
    f = tmp_path / "steps.csv"
    append_rows(f, ["step", "loss"], [{"step": 1, "loss": 0.69}, {"step": 2, "loss": 0.6}])
    with open(f, "a", encoding="utf-8") as out:
        out.write("3,0.")                                   # a task killed in the middle of a write
    keep_rows(f, "step", 5)
    assert read(f) == [{"step": "1", "loss": "0.69"}, {"step": "2", "loss": "0.6"}]


def test_wandb_gets_the_rows_with_the_asked_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    key = tmp_path / "wandb_key"
    key.write_text("abc123\n")
    cfg = {**WB, "key_file": str(key), "dir": str(tmp_path / "wb")}
    m, calls = fake_wandb()
    from bipo.train.tracking import HYPERPARAMETERS
    settings = {**{k: 1 for k in HYPERPARAMETERS}, "pairs_sha256": "ab" * 32, "wandb": cfg, "pairs": "pairs_build.jsonl"}
    t = Tracker({"steps": (tmp_path / "s.csv", {"step": "", "loss": ""})}, cfg, "run-1", settings, wandb_module=m)
    t.log("steps", [{"step": 7, "loss": 0.4}])
    t.finish()
    assert os.environ["WANDB_API_KEY"] == "abc123"
    init = calls["init"]
    assert (init["id"], init["resume"], init["mode"], init["save_code"]) == ("run-1", "allow", "online", False)
    assert init["dir"] == str(tmp_path / "wb") and init["entity"] == "test-entity"
    assert init["config"] == {k: 1 for k in HYPERPARAMETERS}         # no path, file name, hash or key file
    # the user's choice: nothing but the logged numbers (wandb 0.31.0's field names)
    assert init["settings"] == {"disable_git": True, "x_disable_stats": True, "console": "off",
                                "x_save_requirements": False, "x_disable_meta": True}
    assert calls["log"] == [(7, {"steps/loss": 0.4})] and calls["finish"] == 1
    assert calls["define"] == [("epochs/eval_loss", {"summary": "min"})]
    assert read(tmp_path / "s.csv") == [{"step": "7", "loss": "0.4"}]


def test_wandb_refusals(tmp_path):
    with pytest.raises(ConfigError, match="key file"):
        Tracker({}, {**WB, "key_file": str(tmp_path / "none"), "dir": str(tmp_path)}, "r", {}, wandb_module=fake_wandb()[0])
    with pytest.raises(ConfigError, match="lacks"):
        check_wandb({"project": "bipo"}, "f.yaml")
    with pytest.raises(ConfigError, match="mode"):
        check_wandb({**WB, "mode": "cloud"}, "f.yaml")
    with pytest.raises(ConfigError, match="true or false"):
        check_wandb({**WB, "console": "off"}, "f.yaml")
    assert check_wandb(None, "f.yaml") is None


def test_wandb_asked_for_but_not_installed(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__",
                        lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "wandb" else real(name, *a, **k))
    with pytest.raises(ConfigError, match="not installed"):
        Tracker({}, {**WB, "mode": "offline", "key_file": "x", "dir": str(tmp_path)}, "r", {})
