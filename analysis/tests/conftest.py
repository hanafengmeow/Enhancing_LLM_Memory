"""analysis's test setup: ``import analysis`` must come from analysis/src/analysis/ (structure.md section 6) and
``import gen_select``, ``import starts_choice`` and ``import bipo`` from their folders of the same checkout (their
results loaders read the runs); a fake tokenizer whose tokens are the words and ';' of a text; a throwaway data root ($CORE_DATA_ROOT =
analysis/tests/.tmp_data_*/analysis/, its data/inputs/ holding the first three papers of papers_9108.csv with their
Step 1 greedy rows and labels, beside an empty sibling gen_select/ for the sample runs the tests write), so no test
writes under analysis/data/ or gen_select/data/; ``starts`` (common/starts_runs.py): a throwaway
analysis/ beside a hand-written starts_choice/ for the score and final_answer tests; and ``gensel``
(common/gen_select_runs.py): hand-written gen-select runs beside them, for the score sources that read gen-select."""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"

FOLDER = Path(__file__).resolve().parents[1]                 # analysis/
REPO = FOLDER.parent
EXPERIMENT, SIBLING, STARTS, BIPO = "analysis", "gen_select", "starts_choice", "bipo"

# `python -m pytest` from the repo root puts the root first on sys.path, where analysis/ (the folder) would be found as an
# empty namespace package before the package: the packages' own src/ go first, this checkout's.
for name in (EXPERIMENT, SIBLING, STARTS, BIPO):
    sys.path.insert(0, str(REPO / name / "src"))
    if getattr(sys.modules.get(name), "__file__", "") is None:
        del sys.modules[name]
sys.path.insert(0, str(FOLDER / "tests" / "common"))         # the hand-written runs: starts_runs.py, gen_select_runs.py, steer_runs.py


@pytest.fixture(scope="session", autouse=True)
def packages_come_from_their_folders():
    import analysis
    import bipo.tune.results as tune_results
    import gen_select.sample.results as sample_results
    import starts_choice.choose.results as choose_results
    assert Path(analysis.__file__).resolve().parent == FOLDER / "src" / EXPERIMENT
    assert Path(sample_results.__file__).resolve().parents[1] == REPO / SIBLING / "src" / SIBLING
    assert Path(choose_results.__file__).resolve().parents[1] == REPO / STARTS / "src" / STARTS
    assert Path(tune_results.__file__).resolve().parents[1] == REPO / BIPO / "src" / BIPO


class FakeTokenizer:
    """Tokens = the words of a text (each with its leading spaces) and ';' on its own; ids by first appearance."""

    PIECES = re.compile(r";|\s*[^\s;]+|\s+")

    def __init__(self):
        self.ids: dict[str, int] = {}
        self.pieces: list[str] = []

    def encode(self, text: str) -> list[int]:
        out = []
        for piece in self.PIECES.findall(text):
            if piece not in self.ids:
                self.ids[piece] = len(self.pieces)
                self.pieces.append(piece)
            out.append(self.ids[piece])
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces[i] for i in ids)


@pytest.fixture(scope="session")
def fake_tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="session")
def data_root():
    """A throwaway analysis/ (data/inputs/: the first three papers, their greedy rows and labels) beside an empty
    gen_select/, for the whole session."""
    with tempfile.TemporaryDirectory(dir=FOLDER / "tests", prefix=".tmp_data_") as d:
        root = Path(d).resolve() / EXPERIMENT
        inputs = root / "data" / "inputs"
        inputs.mkdir(parents=True)
        (Path(d).resolve() / SIBLING / "data" / "runs").mkdir(parents=True)
        src = FOLDER / "data" / "inputs"
        papers = (src / "papers_9108.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        (inputs / "papers_9108.csv").write_text("".join(papers[:4]), encoding="utf-8")
        ids = [line.split(",", 1)[0] for line in papers[1:4]]
        greedy = [l for l in (src / "step1_open_results.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
                  if json.loads(l)["paper_id"] in ids]
        (inputs / "step1_open_results.jsonl").write_text("".join(greedy), encoding="utf-8")
        labels = (src / "paper_labels_v3.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        (inputs / "paper_labels_v3.csv").write_text(labels[0] + "".join(l for l in labels[1:] if l.split(",", 1)[0] in ids),
                                                   encoding="utf-8")
        yield root


@pytest.fixture(autouse=True)
def use_data_root(data_root, monkeypatch):
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(DATA_ROOT_ENV, str(data_root))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)


@pytest.fixture
def papers(data_root):
    """The three papers of the throwaway inputs, in file order."""
    from shared_core.authorship.papers import load_papers
    return load_papers(data_root / "data" / "inputs" / "papers_9108.csv")


@pytest.fixture
def make_sample_run(data_root, fake_tokenizer):
    """``make(name, answers, model="qwen3-32b", logp=-1.0, n_papers=None)``: a complete gen-select sample run in the
    sibling gen_select/ whose paper i (of the throwaway papers) answered the texts ``answers[i]`` (each a string, or a
    (text, finish_reason) pair), tokens from the fake tokenizer, ``logp`` per token and -0.1 for the end token; returns
    its run reference. ``n_papers`` overrides the card's count."""
    from gen_select.sample.results import SAMPLES_FILE
    from shared_core.authorship.papers import load_papers
    from shared_core.common.files import compress_jsonl
    from shared_core.common.runs import write_run_card

    from analysis.common.experiment import reading

    ids = [p["paper_id"] for p in load_papers(data_root / "data" / "inputs" / "papers_9108.csv")]

    def make(name, answers, model="qwen3-32b", logp=-1.0, n_papers=None):
        with reading(SIBLING):
            from shared_core.common.config import runs_dir
            d = runs_dir("sample") / name
            d.mkdir(parents=True)
            rows = []
            for pid, texts in zip(ids, answers):
                for j, t in enumerate(texts):
                    text, finish = t if isinstance(t, tuple) else (t, "stop")
                    tok = fake_tokenizer.encode(text)
                    rows.append({"paper_id": pid, "sample_index": j, "batch_index": 0, "batch_seed": 0, "text": text,
                                 "finish_reason": finish, "n_tokens": len(tok), "token_ids": tok,
                                 "token_logp": [logp] * len(tok), "end_logp": -0.1 if finish == "stop" else None})
            (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            compress_jsonl(d / SAMPLES_FILE)
            write_run_card(d, status="complete", settings={"model": model, "n_samples": len(answers[0]),
                                                           "n_papers": len(answers) if n_papers is None else n_papers})
        return f"sample/{name}"

    return make


@pytest.fixture
def make_exp(tmp_path):
    """``make(**change)``: a first_name experiment file over the throwaway inputs, its tag unique across the session's tests (the run folders share one data root)."""
    def make(**change):
        n = len(list(tmp_path.iterdir()))
        exp = {"description": "d", "step": "first_name", "model": "qwen3-32b", "tag": f"{tmp_path.name}_{n}", "sample_folder": SIBLING,
               "sample_run": None, "greedy_answers": "step1_open_results.jsonl", "labels": "paper_labels_v3.csv",
               "papers": "papers_9108.csv", "n_boot": 50, "seed": 0, **change}
        f = tmp_path / f"first_name_{n}.yaml"
        f.write_text(json.dumps(exp), encoding="utf-8")
        return f
    return make


@pytest.fixture
def starts(tmp_path, monkeypatch):
    """A throwaway analysis/ (the data root of the test) beside a hand-written starts_choice/ (starts_runs.Starts):
    six papers, and the runs a test writes with its methods."""
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    from starts_runs import Starts
    (tmp_path / EXPERIMENT / "data" / "runs").mkdir(parents=True)
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / EXPERIMENT))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)
    return Starts(tmp_path)


@pytest.fixture
def gensel(starts):
    """Hand-written gen-select runs (gen_select_runs.GenSelect) in a gen_select/ beside the throwaway analysis/ and the
    starts_choice/ of ``starts`` (its input file is the paper table), and analysis's copy of the papers file."""
    from gen_select_runs import GenSelect
    return GenSelect(starts.root)
