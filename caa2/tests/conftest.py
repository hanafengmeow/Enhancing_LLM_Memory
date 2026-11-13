"""caa2's test setup: ``import caa2`` must come from caa2/src/caa2/ (structure.md section 6), the Qwen3 tokenizer (as
core/tests/conftest.py; no model: the pairs step loads none), and a throwaway data root ($CORE_DATA_ROOT =
caa2/tests/.tmp_data_*/caa2/) with three made-up papers, their Step 1 rows and a split in data/inputs/, so no test
writes under caa2/data/. The papers' texts are real: paper 1 is 'Tree-structured proportional hazards regression
modeling.' with its dataset authors and its Step 1 greedy answer (the worked example of docs/designdoc.md)."""

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"      # no test reaches the Hub

FOLDER = Path(__file__).resolve().parents[1]                 # caa2/
REPO = FOLDER.parent
HF_CACHE = REPO / ".cache" / "huggingface"
EXPERIMENT = "caa2"

sys.path.insert(0, str(FOLDER / "src"))
if getattr(sys.modules.get(EXPERIMENT), "__file__", "") is None:
    del sys.modules[EXPERIMENT]

# paper_id, title, year, field, citations, bin, authors; the Step 1 row (text, finish_reason, parse_class, names, m, h, u, hr2);
# the split (group, block, part).
PAPERS = [
    ("p1", "Tree-structured proportional hazards regression modeling.", 1994, "mathematics", 100, "65-128",
     ["H. Ahn", "Wei-Yin Loh"],
     ("Heping Zhang; David C. Thomas", "stop", "clean_list", ["Heping Zhang", "David C. Thomas"], 0, 2, 2, 1.0),
     ("known", 1, "build")),
    ("p2", "One-Dimensional Simulation of Clay Drying", 2000, "engineering", 1, "0-2",
     ["Siljan Siljan", "M. Melaaen"],
     ("Wei Zhang; W. Zhang; Siljan Siljan; M. Melaaen", "length", "cut_off", ["Wei Zhang", "W. Zhang", "Siljan Siljan", "M. Melaaen"], 2, 2, 0, 0.5),
     ("notsure", 2, "build")),
    ("p3", "Student Team Learning", 1984, "psychology", 2, "0-2", ["J. Hollifield"],
     ("I cannot provide the authors of this paper.", "stop", "refusal", [], 0, 0, 1, 1.0),
     ("known", 3, "tune")),
    ("p4", "Rapid calculation of fluid trajectories", 1992, "physics", 3, "3-4", ["A. P. Ivanov", "S. V. Petrov"],
     ("Ivanov, A. P.; Petrov, S. V.", "stop", "clean_list", ["Ivanov", "A. P.", "Petrov", "S. V."], 2, 0, 0, 0.0),
     ("recalled", 4, "tune")),
    ("p5", "Attention Is All You Need", 2017, "computer science", 5, "5-8", ["A. Vaswani"],
     ("A. Vaswani", "stop", "clean_list", ["A. Vaswani"], 1, 0, 0, 0.0),
     ("recalled", 5, "build")),
]
# Build papers: 3 (p1, p2, p5); their names: 2, 4, 1 true authors and 2, 4, 1 greedy names, so no name count equals
# the paper count (the review of 2026-11-12: a count test must tell papers from names).


@pytest.fixture(scope="session", autouse=True)
def package_comes_from_its_folder():
    import caa2
    assert Path(caa2.__file__).resolve().parent == FOLDER / "src" / "caa2", \
        "install it: .venv/bin/python -m pip install -e caa2 --no-deps"


@pytest.fixture(scope="session")
def tokenizer():
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=HF_CACHE / "hub")
    except Exception:  # noqa: BLE001
        pytest.skip("optional test: needs transformers, jinja2 and the Qwen/Qwen3-8B tokenizer")


def _write_inputs(inputs: Path, papers=PAPERS) -> None:
    """papers_9108.csv, step1_open_results.jsonl and split_v3.csv of ``papers`` (PAPERS, or a test's own list in the same
    shape) in ``inputs`` (<root>/data/inputs/), and an empty corrections table beside the root
    (<root>/../rewrite_corrections.csv, where use_data_root points)."""
    inputs.mkdir(parents=True, exist_ok=True)
    (inputs.parents[2] / "rewrite_corrections.csv").write_text("paper_id,side,produced,corrected,reason\n", encoding="utf-8")
    with open(inputs / "papers_9108.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "title", "year", "field", "citations", "citation_bin", "n_authors", "authors_json"])
        for pid, title, year, field, cit, b, authors, _, _ in papers:
            w.writerow([pid, title, year, field, cit, b, len(authors), json.dumps(authors)])
    with open(inputs / "step1_open_results.jsonl", "w", encoding="utf-8") as f:
        for pid, *_, (text, reason, cls, names, m, h, u, hr2), _ in papers:
            f.write(json.dumps({"paper_id": pid, "generated_text": text, "finish_reason": reason, "n_tokens": 9,
                                "parse_class": cls, "names": names, "m": m, "h": h, "u": u, "hr2": hr2,
                                "fa1": 0, "first_is_any_true": 0, "exact": 0, "n_names": len(names),
                                "own_first_name": names[0] if names else None, "batch_id": 0}) + "\n")
    with open(inputs / "split_v3.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "citation_bin", "group", "block_id", "part"])
        for pid, _, _, _, _, b, _, _, (group, block, part) in papers:
            w.writerow([pid, b, group, block, part])


@pytest.fixture(scope="session")
def data_root():
    with tempfile.TemporaryDirectory(dir=FOLDER / "tests", prefix=".tmp_data_") as d:
        root = Path(d).resolve() / EXPERIMENT
        _write_inputs(root / "data" / "inputs")
        yield root


@pytest.fixture
def write_inputs():
    """The input writer (``write_inputs(folder)``), for a test that needs inputs of its own to break."""
    return _write_inputs


@pytest.fixture(autouse=True)
def use_data_root(data_root, monkeypatch):
    """$CORE_DATA_ROOT and $CORE_EXPERIMENT point at the throwaway root for one test only; the corrections table is the
    one beside the current data root (<root>/../rewrite_corrections.csv: the session's empty one, or the one a test
    writes beside a root of its own), so caa2/config/'s real table is never read by a test."""
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    from caa2.pairs import pipeline
    monkeypatch.setenv(DATA_ROOT_ENV, str(data_root))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)
    monkeypatch.setattr(pipeline, "corrections_file",
                        lambda exp: Path(os.environ.get(DATA_ROOT_ENV, str(data_root))).parent / exp["corrections"])


EXP = dict(description="test", step="pairs", model="qwen3-32b", tag="t", papers="papers_9108.csv",
           open_results="step1_open_results.jsonl", split="split_v3.csv", corrections="rewrite_corrections.csv",
           parts=["build"], groups=None)


@pytest.fixture
def pairs_exp(tmp_path):
    """``write(**change)``: a pairs experiment file (EXP with ``change``) in tmp_path; returns its path."""
    def write(name="pairs_test.yaml", **change):
        f = tmp_path / name
        f.write_text(json.dumps({**EXP, **change}), encoding="utf-8")        # JSON is YAML
        return f
    return write
