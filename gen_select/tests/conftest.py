"""gen_select's test setup: ``import gen_select`` must come from gen_select/src/gen_select/ (structure.md section 6),
the Qwen3 tokenizer and a tiny random Qwen3 model (as core/tests/conftest.py), and a throwaway data root
($CORE_DATA_ROOT = gen_select/tests/.tmp_data_*/gen_select/, with three papers in data/inputs/), so no test writes
under gen_select/data/."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# No test reaches the Hugging Face Hub: a run that loads the experiment's model (Qwen3-32B) when a test forgot its
# tiny model fails at once instead of downloading 65 GB (2026-10-28: a refusal test with its check removed did).
os.environ["HF_HUB_OFFLINE"] = "1"

FOLDER = Path(__file__).resolve().parents[1]                 # gen_select/
REPO = FOLDER.parent
HF_CACHE = REPO / ".cache" / "huggingface"
EXPERIMENT = "gen_select"

# `python -m pytest` from the repo root puts the root first on sys.path, where gen_select/ (the folder) would be found
# as an empty namespace package before the installed one: the package's own src/ goes first.
sys.path.insert(0, str(FOLDER / "src"))
if getattr(sys.modules.get(EXPERIMENT), "__file__", "") is None:
    del sys.modules[EXPERIMENT]


@pytest.fixture(scope="session", autouse=True)
def package_comes_from_its_folder():
    import gen_select
    assert Path(gen_select.__file__).resolve().parent == FOLDER / "src" / "gen_select", \
        "install it: .venv/bin/python -m pip install -e gen_select --no-deps"


@pytest.fixture(scope="session")
def tokenizer():
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=HF_CACHE / "hub")
    except Exception:  # noqa: BLE001
        pytest.skip("optional test: needs transformers, jinja2 and the Qwen/Qwen3-8B tokenizer")


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    torch = pytest.importorskip("torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    model.generation_config.top_k, model.generation_config.top_p = 20, 0.95   # as Qwen3's generation_config.json
    return model


@pytest.fixture(scope="session")
def data_root():
    """A throwaway gen_select/ with the first three papers in data/inputs/papers_9108.csv, for the whole session."""
    with tempfile.TemporaryDirectory(dir=FOLDER / "tests", prefix=".tmp_data_") as d:
        root = Path(d).resolve() / EXPERIMENT
        inputs = root / "data" / "inputs"
        inputs.mkdir(parents=True)
        lines = (FOLDER / "data" / "inputs" / "papers_9108.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        (inputs / "papers_9108.csv").write_text("".join(lines[:4]), encoding="utf-8")
        yield root


@pytest.fixture(autouse=True)
def use_data_root(data_root, monkeypatch):
    """$CORE_DATA_ROOT and $CORE_EXPERIMENT point at the throwaway root for one test only (monkeypatch restores them),
    so they never leak into later tests, core's or subprocesses."""
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(DATA_ROOT_ENV, str(data_root))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)


@pytest.fixture
def make_group_run(tmp_path):
    """A factory of Step 2 runs for the steps that ask questions about one (choose; common/group_run.py):
    ``make(name, answers, model=..., papers_sha256=..., rankings=..., people_rankings=...)`` writes a complete sample
    run whose paper i (of the throwaway papers file) answered ``answers[i]``, groups it (rule count_then_names, people's
    rule answer_count, k = the answers per paper) and returns ``(group run ref, paper ids)``. ``papers_sha256`` overrides the sample run's papers file hash."""
    import json

    from gen_select.group import pipeline as group_pipeline
    from gen_select.sample.results import SAMPLES_FILE
    from shared_core.authorship.papers import load_papers
    from shared_core.common.config import path, runs_dir
    from shared_core.common.files import compress_jsonl, sha256_file
    from shared_core.common.runs import write_run_card

    def make(name, answers, model="qwen3-32b", papers_sha256=None, rankings=("count_then_names",),
             people_rankings=("answer_count",)):
        papers_file = path("data") / "inputs" / "papers_9108.csv"
        ids = [p["paper_id"] for p in load_papers(papers_file)][:len(answers)]
        k = len(answers[0])
        d = runs_dir("sample") / name
        d.mkdir(parents=True)
        rows = [{"paper_id": pid, "sample_index": j, "batch_index": 0, "batch_seed": 0, "text": t,
                 "finish_reason": "stop", "n_tokens": 3, "token_ids": [1], "token_logp": [-1.0], "end_logp": None}
                for pid, texts in zip(ids, answers) for j, t in enumerate(texts)]
        (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        compress_jsonl(d / SAMPLES_FILE)
        write_run_card(d, status="complete", settings={"model": model, "n_samples": k, "n_papers": len(ids),
                                                       "papers_sha256": papers_sha256 or sha256_file(papers_file)})
        f = tmp_path / f"group_{name}.yaml"
        f.write_text(json.dumps({"description": "d", "step": "group", "model": model, "tag": name,
                                 "sample_run": f"sample/{name}", "k": k, "rankings": list(rankings),
                                 "people_rankings": list(people_rankings)}), encoding="utf-8")
        return f"group/{group_pipeline.run_group(f).name}", ids

    return make


@pytest.fixture
def choose_exp(tmp_path):
    """A factory of choose experiment files (tests/choose/): ``write(group_run, question="lists", **change)`` writes
    ``choose_<question>_<tag>.yaml`` with every key of the step (all options, seed 42, 3 orders, batch 2, 4 new
    tokens; tag ``ch-<question>``), ``change`` replacing or adding keys, and returns its path."""
    import json

    def write(group_run, question="lists", **change):
        exp = {"description": "d", "step": "choose", "model": "qwen3-32b", "tag": f"ch-{question}",
               "group_run": group_run, "question": question, "prompt": f"mc_choose_{question}.txt", "options": "all", "rule": None,
               "papers": "papers_9108.csv", "paper_fraction": None, "seed": 42, "n_orders": 3,
               "batch_order": "length", "batch_size": 2, "max_new_tokens": 4, **change}
        f = tmp_path / f"choose_{question}_{exp['tag']}.yaml"
        f.write_text(json.dumps(exp), encoding="utf-8")
        return f

    return write
