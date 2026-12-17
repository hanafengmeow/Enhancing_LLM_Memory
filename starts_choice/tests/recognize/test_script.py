"""The command line (scripts/recognize/run.py) and the two smoke-test job specs (jobs/recognize_*_smoke.job): the
arguments reach run_recognize unchanged; --limit 5 makes the smoke run on the tiny model; each spec runs its method's
experiment file on Qwen3-32B's pool of 8 starts for 5 papers."""

import importlib.util
import re
import shlex
from pathlib import Path

import pytest

from shared_core.common.files import iter_jsonl_resume

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
SCRIPT = FOLDER / "scripts" / "recognize" / "run.py"


def _script():
    spec = importlib.util.spec_from_file_location("recognize_run_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _called(seen: dict) -> dict:
    """The arguments run_recognize was called with, by name (positional or keyword)."""
    return {**dict(zip(("exp_name", "model_key", "k"), seen["args"])), **seen["kwargs"]}


def test_the_arguments_reach_the_pipeline(monkeypatch):
    script, seen = _script(), {}
    monkeypatch.setattr(script, "run_recognize", lambda *a, **k: seen.update(args=a, kwargs=k) or "done")
    assert script.main(["--exp", "recognize_binary_v1.yaml", "--model", "olmo-3.1-32b", "--k", "16", "--shard", "2/3",
                        "--accept-code-change", "the prompt's comment only"]) == "done"
    called = _called(seen)
    assert called["exp_name"] == "recognize_binary_v1.yaml" and called["model_key"] == "olmo-3.1-32b" and called["k"] == 16
    assert (called["shard"], called["limit"], called["accept_code_change"]) == ((2, 3), None, "the prompt's comment only")


@pytest.mark.parametrize("argv", [["--model", "qwen3-32b", "--k", "8"], ["--exp", "x.yaml", "--k", "8"],
                                  ["--exp", "x.yaml", "--model", "qwen3-32b"], ["--exp", "x.yaml", "--model", "qwen3-32b", "--k", "eight"]])
def test_exp_model_and_k_are_required(argv):
    with pytest.raises(SystemExit):
        _script().main(argv)


def test_limit_five_is_the_smoke_run(bound_exp, tiny_model, tokenizer):
    exp, _ = bound_exp("binary")
    d = _script().main(["--exp", str(exp), "--model", "qwen3-32b", "--k", "8", "--limit", "5"], model=tiny_model, tokenizer=tokenizer)
    assert Path(d).name.endswith("_qwen3-32b_binary-k8-v1-smoke5")
    assert [p["paper_id"] for p in iter_jsonl_resume(Path(d) / "papers.jsonl")] == ["p1", "p2", "p3", "p4", "p5"]


@pytest.mark.parametrize("method", ["binary", "comparative"])
def test_each_method_has_a_smoke_job_on_qwen3_32b_k8_five_papers(method, monkeypatch):
    text = (FOLDER / "jobs" / f"recognize_{method}_smoke.job").read_text()
    script = re.search(r"^JOB_SCRIPT=(\S+)", text, re.M).group(1)
    args = shlex.split(re.search(r"^JOB_ARGS=\((.*)\)", text, re.M).group(1))
    assert script == "starts_choice/scripts/recognize/run.py" and re.search(r"^JOB_GPU=\S+", text, re.M)
    version = {"binary": "v1", "comparative": "v2"}[method]       # B's smoke test asks the v2 prompt (the reply rule, 2026-12-17)
    assert args == ["--exp", f"recognize_{method}_{version}.yaml", "--model", "qwen3-32b", "--k", "8", "--limit", "5"]
    assert not re.search("[\\u3000-\\u9fff\\uac00-\\ud7af]", text)              # no CJK in a job spec
    module, seen = _script(), {}
    monkeypatch.setattr(module, "run_recognize", lambda *a, **k: seen.update(args=a, kwargs=k))
    module.main(args)                                                        # the job's arguments parse
    called = _called(seen)
    assert (called["exp_name"], called["model_key"], called["k"], called["limit"]) == (f"recognize_{method}_{version}.yaml", "qwen3-32b", 8, 5)
