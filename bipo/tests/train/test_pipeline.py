"""The train step end to end on the tiny model: the files and their row counts, the best epoch, the same command again
does nothing, a stopped run resumes to exactly the vector an uninterrupted run reaches, --layer, and the refusals."""

import json

import pytest
import yaml

torch = pytest.importorskip("torch")

from shared_core.common.config import ConfigError  # noqa: E402
from shared_core.common.files import read_jsonl  # noqa: E402
from shared_core.common.runs import read_run_card  # noqa: E402

import bipo.train.pipeline as pipeline  # noqa: E402
from bipo.train.pipeline import epoch_plan, new_best, run_train  # noqa: E402
from bipo.train.results import (EPOCHS_FILE, EVAL_FILE, PAIR_LOG_FILE, STEPS_FILE, load_epochs, load_steps,  # noqa: E402
                                load_vector, vector_file)

EXP = {"description": "d", "step": "train", "model": "qwen3-32b", "tag": "t", "pairs": "pairs_build.jsonl",
       "eval_pairs": "pairs_tune.jsonl", "caa_vector": "caa.pt", "groups": ["known"], "eval_groups": ["known"],
       "version": "rewritten", "layer": 1, "positions": "all", "beta": 0.1, "learning_rate": 0.01, "weight_decay": 0.05,
       "adam_betas": [0.9, 0.999], "adam_epsilon": 1.0e-8, "warmup_steps": 1, "max_grad_norm": 1.0, "batch_size": 2,
       "eval_batch_size": 4, "epochs": 2, "seed": 11, "wandb": None}


@pytest.fixture
def exp_file(tmp_path, data_root):
    torch.save({"vector": torch.ones(3, 32)}, data_root / "data" / "inputs" / "caa.pt")

    def write(**change):
        f = tmp_path / f"train_{change.get('tag', 't')}.yaml"
        f.write_text(yaml.safe_dump({**EXP, **change}), encoding="utf-8")
        return f
    return write


def test_a_run_writes_every_file_and_completes(exp_file, tokenizer, tiny_model):
    d = run_train(exp_file(), model=tiny_model, tokenizer=tokenizer)
    assert d.name.endswith("_qwen3-32b_t-L1")
    card = read_run_card(d)
    assert card["status"] == "complete" and card["settings"]["n_pairs"] == 6 and card["settings"]["layer"] == 1
    assert card["best_epoch"] in (1, 2) and card["written"] == {"epochs": 2}
    assert len(load_steps(f"train/{d.name}")) == 6                                  # 2 epochs x 3 batches of 2
    epochs = load_epochs(f"train/{d.name}")
    assert epochs["epoch"].tolist() == [1, 2] and epochs["cos_previous"].isna().tolist() == [True, False]
    assert epochs["cos_caa"].notna().all() and (epochs["eval_kl_plus"] > 0).all() and (epochs["rel_norm"] > 0).all()
    running = epochs["eval_loss"].cummin()
    expected = [1] + [int(a < b) for a, b in zip(epochs["eval_loss"][1:], running[:-1])]
    assert epochs["best_so_far"].tolist() == expected
    assert len(read_jsonl(d / PAIR_LOG_FILE)) == 12 and len(read_jsonl(d / EVAL_FILE)) == 3 + 2 * 2 * 3
    v = load_vector(f"train/{d.name}", 2)
    assert v["epoch"] == 2 and v["vector"].dtype == torch.float32 and v["norm"] > 0
    assert (d / "README.md").exists()
    assert run_train(exp_file(), model=tiny_model, tokenizer=tokenizer) == d          # complete: nothing to do


def test_a_stopped_run_resumes_to_the_same_vector(exp_file, tokenizer, tiny_model, monkeypatch):
    whole = run_train(exp_file(tag="a"), model=tiny_model, tokenizer=tokenizer)
    real, calls = pipeline.train_step, {"n": 0}

    def stop_in_epoch_two(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5:                                    # epoch 2, its second batch
            raise RuntimeError("killed")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "train_step", stop_in_epoch_two)
    with pytest.raises(RuntimeError, match="killed"):
        run_train(exp_file(tag="b"), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "train_step", real)
    part = run_train(exp_file(tag="b"), model=tiny_model, tokenizer=tokenizer)
    assert torch.equal(torch.load(vector_file(whole, 2))["vector"], torch.load(vector_file(part, 2))["vector"])
    assert len(load_steps(f"train/{part.name}")) == 6 and len(read_jsonl(part / PAIR_LOG_FILE)) == 12
    assert (part / STEPS_FILE).exists() and len(load_epochs(f"train/{part.name}")) == 2


def test_the_epoch_check_runs_under_plus_and_minus_v(exp_file, tokenizer, tiny_model):
    """eval_pairs.jsonl's sign -1 rows are the eval pairs under -v of the saved vector, sign +1 under +v (checked by
    recomputing them on the model), so eval_loss_minus and best_epoch read the right numbers."""
    from bipo.train.pairs import read_pairs, select_pairs
    from bipo.train.steps import eval_logps
    from bipo.train.vector import SteeringVector, attached
    d = run_train(exp_file(), model=tiny_model, tokenizer=tokenizer)
    rows = [r for r in read_jsonl(d / EVAL_FILE) if r["epoch"] == 2]
    pairs, _ = select_pairs(read_pairs(pipeline.input_file("pairs_tune.jsonl")), ["known"], "rewritten")
    v = SteeringVector(32, init=load_vector(f"train/{d.name}", 2)["vector"])
    with attached(tiny_model, 1, v):
        for sign in (1, -1):
            again = eval_logps(tiny_model, tokenizer, v, pairs, sign, 4)
            stored = [r for r in rows if r["sign"] == sign]
            assert [r["paper_id"] for r in stored] == [r["paper_id"] for r in again]
            assert all(a["logp_pos"] == pytest.approx(b["logp_pos"], abs=1e-4) for a, b in zip(stored, again))


def test_a_torn_last_line_does_not_stop_the_resume(exp_file, tokenizer, tiny_model, monkeypatch):
    whole = run_train(exp_file(tag="w"), model=tiny_model, tokenizer=tokenizer)
    real, calls = pipeline.train_step, {"n": 0}

    def stop(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("killed")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "train_step", stop)
    with pytest.raises(RuntimeError):
        run_train(exp_file(tag="x"), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "train_step", real)
    part = next((pipeline.path("data") / "runs" / "train").glob("*_x-L1"))
    for f, torn in ((PAIR_LOG_FILE, '{"step": 5, "epo'), (STEPS_FILE, "5,2,1,0.0")):
        with open(part / f, "a", encoding="utf-8") as out:
            out.write(torn)
    run_train(exp_file(tag="x"), model=tiny_model, tokenizer=tokenizer)
    assert torch.equal(torch.load(vector_file(whole, 2))["vector"], torch.load(vector_file(part, 2))["vector"])
    assert len(read_jsonl(part / PAIR_LOG_FILE)) == 12 and len(load_steps(f"train/{part.name}")) == 6


def test_layer_override_names_the_run(exp_file, tokenizer, tiny_model):
    d = run_train(exp_file(epochs=1), layer=2, limit=4, model=tiny_model, tokenizer=tokenizer)
    assert d.name.endswith("_t-L2-smoke4") and read_run_card(d)["settings"]["layer"] == 2
    assert read_run_card(d)["settings"]["n_pairs"] == 4


def test_epoch_plan_depends_on_the_seed_and_epoch_only():
    a = epoch_plan(7, 2, 11, 3)
    assert a == epoch_plan(7, 2, 11, 3) and a != epoch_plan(7, 2, 11, 4)
    assert sorted(i for b, _ in a for i in b) == list(range(7)) and len(a) == 4
    ds = [d for _, d in epoch_plan(400, 4, 11, 1)]                       # 100 batches: both signs, about half each
    assert set(ds) == {1, -1} and 30 < ds.count(1) < 70


@pytest.mark.parametrize("change, match", [({"positions": "p1_and_generated"}, "positions"),
                                           ({"step": "steer"}, "step"), ({"epochs": 0}, "epochs"),
                                           ({"groups": []}, "groups"), ({"wandb": {"project": "x"}}, "lacks")])
def test_bad_settings_are_refused(exp_file, change, match):
    with pytest.raises(ConfigError, match=match):
        pipeline.load_experiment(exp_file(**change))


def test_unknown_and_missing_keys_are_refused(tmp_path, data_root):
    f = tmp_path / "x.yaml"
    f.write_text(yaml.safe_dump({**EXP, "lr": 1}), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown"):
        pipeline.load_experiment(f)
    f.write_text(yaml.safe_dump({k: v for k, v in EXP.items() if k != "seed"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        pipeline.load_experiment(f)


def test_the_experiment_files_load():
    for name in ("train_rewritten.yaml", "train_verbatim.yaml"):
        exp = pipeline.load_experiment(name)
        assert exp["version"] in name and exp["positions"] == "all" and exp["beta"] == 0.1


def test_the_script_runs_the_step(exp_file, tokenizer, tiny_model, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run", Path(pipeline.FOLDER) / "scripts" / "train" / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    run.main(["--exp", str(exp_file(epochs=1)), "--layer", "0"], model=tiny_model, tokenizer=tokenizer)
    assert json.loads(next((pipeline.path("data") / "runs" / "train").glob("*_t-L0/run.json")).read_text())["status"] == "complete"
    assert EPOCHS_FILE == "epochs.csv"


def test_new_best_marks_only_a_lower_loss():
    assert [new_best(0.6, None), new_best(0.5, 0.6), new_best(0.6, 0.5), new_best(0.5, 0.5)] == [1, 1, 0, 0]
