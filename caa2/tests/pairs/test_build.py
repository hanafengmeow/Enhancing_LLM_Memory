"""scripts/pairs/build.py: the documented command works outside the tests' environment, i.e. the script registers the
experiment itself (shared_core.common.config.use_experiment) so the core finds caa2/data/ (review of 2026-11-12, P1:
without it the command raised ConfigError and only ran under the tests' $CORE_EXPERIMENT)."""

import importlib.util
from pathlib import Path

from shared_core.common import config
from shared_core.common.files import read_jsonl

from caa2.pairs import pipeline
from caa2.pairs.results import PAIRS_FILE

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "pairs" / "build.py"


def load_script():
    spec = importlib.util.spec_from_file_location("caa2_build_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_command_runs_without_the_tests_environment(pairs_exp, tokenizer, data_root, tmp_path, monkeypatch, write_inputs):
    """As on the command line: neither $CORE_EXPERIMENT nor $CORE_DATA_ROOT is set, so the core must learn the
    experiment from the script; its data/ is REPO/caa2/, pointed at a throwaway copy here."""
    repo = tmp_path / "repo"
    write_inputs(repo / "caa2" / "data" / "inputs")
    (repo / "caa2" / "src" / "caa2").mkdir(parents=True)                    # use_experiment checks the folder exists
    (repo / "experiments.txt").write_text("caa2 test\n", encoding="utf-8")
    monkeypatch.delenv(config.EXPERIMENT_ENV, raising=False)
    monkeypatch.delenv(config.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(config, "REPO", repo)
    monkeypatch.setattr(config, "REGISTRY", repo / "experiments.txt")
    monkeypatch.setattr(pipeline, "corrections_file", lambda exp: repo / exp["corrections"])   # write_inputs put an empty table there
    load_script().main(["--exp", str(pairs_exp(tag="cmd"))], tokenizer=tokenizer)
    runs = list((repo / "caa2" / "data" / "runs" / "pairs").glob("*_cmd"))
    assert len(runs) == 1 and len(read_jsonl(runs[0] / PAIRS_FILE)) == 3
