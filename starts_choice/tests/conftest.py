"""starts_choice's test setup: ``import starts_choice`` must come from starts_choice/src/starts_choice/ (structure.md
section 6); the Qwen3 tokenizer and a tiny random Qwen3 model (no GPU); and a throwaway data root per test
($CORE_DATA_ROOT = <tmp>/starts_choice), so no test reads or writes starts_choice/data/. The six made-up papers of
PAPERS are the worked example of the tests: their stored greedy answers and ordinary samples are written by hand, so
the candidates of the ordinary pool are known without a model."""

import json
import os
import sys
from pathlib import Path

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"          # a test that forgot its tiny model fails at once instead of downloading 65 GB

FOLDER = Path(__file__).resolve().parents[1]                 # starts_choice/
EXPERIMENT = "starts_choice"

sys.path.insert(0, str(FOLDER / "src"))
sys.path.insert(0, str(FOLDER / "tests" / "judge"))      # the judge tests' shared fakes (fakes.py)
if getattr(sys.modules.get(EXPERIMENT), "__file__", "") is None:
    del sys.modules[EXPERIMENT]

# paper_id, title, year, field, citation bin, author block, group, true authors, the stored greedy answer, 4 stored samples
PAPERS = [
    ("p1", "Tree-structured proportional hazards regression modeling.", 1994, "mathematics", "0-2", 1, "known",
     ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"], "Zed Nobody; Ann Lee",
     ["Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee"]),
    ("p2", "One-Dimensional Simulation of Clay Drying", 2000, "mathematics", "0-2", 2, "known",
     ["Eve Stone"], "Max Other", ["Max Other", "Eve Stone", "Eve Stone", "Eve Stone"]),
    ("p3", "Student Team Learning", 1984, "psychology", "33-64", 3, "known",
     ["Flo Ward", "Gus Hill"], "Flo Ward; Gus Hill", ["Ned Stray", "Ned Stray", "Flo Ward", "Gus Hill"]),
    ("p4", "Rapid calculation of fluid trajectories", 1992, "mathematics", "0-2", 4, "unknown",
     ["Hal Young"], "I cannot provide the authors of this paper.", ["Pat Guess", "Sam Guess", "Hal Young", ""]),
    ("p5", "Attention Is All You Need", 2017, "computer science", "4097+", 5, "recalled",
     ["Ivy Chen", "Jo Kim"], "Ivy Chen; Jo Kim", ["Ivy Chen; Jo Kim", "Ivy Chen", "Ivy Chen; Jo Kim", "Jo Kim"]),
    ("p6", "A note on the stability of thin films", 1975, "psychology", "33-64", 6, "notsure",
     ["Kay Moss"], "Lou Reed", ["Lou Reed", "Kay Moss", "Lou Reed", "Flo Ward"]),      # its 4th sample names p3's author
]
SETTINGS = dict(description="test", step="answer", model="qwen3-32b", tag="t", papers=["papers_tune.jsonl"], pool="ordinary",
                n_candidates=4, max_new_tokens=8, batch_size=4)


@pytest.fixture(scope="session", autouse=True)
def package_comes_from_its_folder():
    import starts_choice
    assert Path(starts_choice.__file__).resolve().parent == FOLDER / "src" / "starts_choice", \
        "install it: .venv/bin/python -m pip install -e starts_choice --no-deps"


def _cache() -> Path | None:
    """The Hugging Face cache holding the Qwen3-8B tokenizer: .cache/huggingface/hub of the repository or of a folder
    above it (a git worktree lies inside the main checkout, whose cache it uses)."""
    for root in (FOLDER.parent, *FOLDER.parent.parents):
        c = root / ".cache" / "huggingface" / "hub"
        if (c / "models--Qwen--Qwen3-8B").exists():
            return c
    return None


@pytest.fixture(scope="session")
def tokenizer():
    cache = _cache()
    if cache is None:
        pytest.skip("optional test: needs the Qwen/Qwen3-8B tokenizer in a .cache/huggingface/hub at or above the repository")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=cache)
    except Exception:  # noqa: BLE001
        pytest.skip("optional test: needs transformers, jinja2 and the Qwen/Qwen3-8B tokenizer")


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    """A tiny random Qwen3 model (2 layers), in eval mode; no test changes it."""
    torch = pytest.importorskip("torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def _input_rows(part: str = "tune", question=lambda title, year: f"Q: {title} ({year})") -> list[dict]:
    """The input rows of PAPERS (cohort.INPUT_FIELDS); ``question(title, year)`` gives the stored question."""
    return [{"paper_id": pid, "title": title, "year": year, "field": field, "citation_bin": b, "block_id": block,
             "group": group, "part": part, "question": question(title, year), "greedy_text": greedy, "greedy_finish": "stop",
             "ordinary_samples": [{"sample_index": i, "text": t, "finish_reason": "stop", "n_tokens": 5 + i}
                                  for i, t in enumerate(samples)],
             "gold": {"authors": authors}}
            for pid, title, year, field, b, block, group, authors, greedy, samples in PAPERS]


def _write_rows(file: Path, rows: list[dict]) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return file


@pytest.fixture
def input_rows():
    """``rows(part="tune", question=...)``: the input rows of PAPERS, with a placeholder question (no tokenizer)."""
    return _input_rows


@pytest.fixture
def write_rows():
    """``write(file, rows)``: a JSON-lines file."""
    return _write_rows


def _use_root(monkeypatch, root: Path) -> Path:
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)
    return root


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """$CORE_DATA_ROOT and $CORE_EXPERIMENT point at a throwaway starts_choice/ for one test only."""
    return _use_root(monkeypatch, tmp_path / EXPERIMENT)


def _write_inputs(root: Path, tokenizer) -> None:
    """data/inputs/papers_tune.jsonl and papers_test.jsonl of PAPERS under ``root``, each stored question the open
    question in the tokenizer's chat template (what the answer step checks)."""
    from shared_core.prompt import open_prompt
    for part in ("tune", "test"):
        _write_rows(root / "data" / "inputs" / f"papers_{part}.jsonl",
                    _input_rows(part, lambda title, year: open_prompt(tokenizer, title, year)))


@pytest.fixture
def inputs(data_root, tokenizer):
    """The two input files in the test's data root; returns the root."""
    _write_inputs(data_root, tokenizer)
    return data_root


def _exp_file(folder: Path, name: str, settings: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / name
    f.write_text(json.dumps(settings), encoding="utf-8")        # JSON is YAML
    return f


@pytest.fixture
def answer_exp(tmp_path):
    """``write(name="answer_t.yaml", drop=(), **change)``: an answer experiment file (SETTINGS with ``change``, without
    the keys of ``drop``); its path."""
    return lambda name="answer_t.yaml", drop=(), **change: _exp_file(
        tmp_path / "exp", name, {k: v for k, v in {**SETTINGS, **change}.items() if k not in drop})


@pytest.fixture(scope="module")
def answered(tmp_path_factory, tokenizer, tiny_model):
    """A data root with the two shard runs of SETTINGS on the tune input (tags t-s1of2, t-s2of2), made once per test
    module; ``(root, [the two run folders], the answer experiment file)``. A test that changes run folders copies the
    root first (``copy_root``)."""
    from starts_choice.answer.pipeline import run_answer
    root = tmp_path_factory.mktemp("answered") / EXPERIMENT
    _write_inputs(root, tokenizer)
    exp = _exp_file(root.parent / "exp", "answer_t.yaml", SETTINGS)
    with pytest.MonkeyPatch.context() as mp:
        _use_root(mp, root)
        runs = [run_answer(exp, shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    return root, runs, exp


@pytest.fixture
def copy_root(answered, tmp_path, monkeypatch):
    """A copy of the ``answered`` data root that the test may change, set as the test's data root; returns it."""
    import shutil
    root = tmp_path / "copy" / EXPERIMENT
    shutil.copytree(answered[0], root)
    return _use_root(monkeypatch, root)


# ── a judge run and a lists run on the ``answered`` candidates (the lists and the choose tests) ─────────────────────────

LISTS = dict(description="test", step="lists", model="qwen3-32b", tag="l", answer_tag="t", shards=2, papers=["papers_tune.jsonl"],
             judge_tag="j", first_candidates="all", keep=["names", "names_plus_text"], exclude_flags=[], workers=1)


@pytest.fixture
def lists_exp(tmp_path):
    def write(name="lists_l.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**LISTS, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


@pytest.fixture
def judged(copy_root, tmp_path, monkeypatch):
    """``judge(labels_of=None, names_of=None, **change)``: a complete judge run on the copied data root (a fake judge, no
    network). ``labels_of``
    and ``names_of``: {first candidate text of a paper: its labels / {candidate: names read}}; any other paper's
    candidates are names, an empty text no_names. Returns the run folder."""
    from fakes import JUDGE, answer, sync
    from starts_choice.judge.pipeline import run_judge

    def judge(labels_of=None, names_of=None, **change):
        def reply(texts):
            labels = (labels_of or {}).get(texts[0]) or ["no_names" if not t.strip() else "names" for t in texts]
            return answer(labels, (names_of or {}).get(texts[0]))
        sync(monkeypatch, reply)
        f = tmp_path / "exp" / f"judge_{change.get('tag', 'j')}.yaml"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({**JUDGE, **change}), encoding="utf-8")
        return run_judge(f)
    return judge



# ── greedy runs (the greedy step's reader tests) ─────────────────────────────────────────────────────────────────────

GREEDY = dict(description="test", step="greedy", model="qwen3-32b", tag="g", papers=["papers_tune.jsonl"], max_new_tokens=6,
              batch_size=4)


@pytest.fixture(scope="module")
def greedy_runs(tmp_path_factory, tokenizer, tiny_model):
    """A data root with the greedy run of GREEDY on the tune input (tag g) and its two shard runs (g-s1of2, g-s2of2),
    made once per test module; ``(root, whole run, [shard runs])``."""
    from starts_choice.greedy.pipeline import run_greedy
    root = tmp_path_factory.mktemp("greedy") / EXPERIMENT
    _write_inputs(root, tokenizer)
    exp = _exp_file(root.parent / "exp", "greedy_g.yaml", GREEDY)
    with pytest.MonkeyPatch.context() as mp:
        _use_root(mp, root)
        whole = run_greedy(exp, model=tiny_model, tokenizer=tokenizer)
        shards = [run_greedy(exp, shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    return root, whole, shards


@pytest.fixture
def greedy_root(greedy_runs, tmp_path, monkeypatch):
    """A copy of ``greedy_runs``' data root that the test may change, set as its data root; the same triple in the copy."""
    import shutil
    src, whole, shards = greedy_runs
    root = tmp_path / "copy" / EXPERIMENT
    shutil.copytree(src, root)
    _use_root(monkeypatch, root)
    return root, root / whole.relative_to(src), [root / s.relative_to(src) for s in shards]
