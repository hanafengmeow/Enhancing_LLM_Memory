"""The reverse_score run and its read, end to end on a tiny random model and the real copied inputs, in a throwaway
data root: the rows are one per paper, side and title, the run is complete, and the read writes its three tables."""

import csv
import importlib.util
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("experimental.reverse_score.scoring")       # Codex's module: the run cannot be tested before it is on this branch

from shared_core.common import config                                            # noqa: E402
from shared_core.common.files import iter_jsonl_resume                          # noqa: E402
from shared_core.common.runs import is_finished, read_run_card, run_ref         # noqa: E402

FOLDER = Path(__file__).resolve().parents[2]                                     # experimental/
pytestmark = pytest.mark.real_data


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"reverse_score_{name}", FOLDER / "scripts" / "reverse_score" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ByteTokenizer:
    """One token per byte (as tests/reverse_score/test_scoring.py's): no checkpoint, no network."""
    pad_token_id, eos_token_id, chat_template = 0, 257, None

    def convert_tokens_to_ids(self, token):
        return 257 if token == "<|im_end|>" else -1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [b + 1 for b in text.encode("utf-8")]}


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(17)
    cfg = transformers.Qwen3Config(vocab_size=258, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                                   pad_token_id=0, eos_token_id=257, attention_dropout=0.0)
    return transformers.Qwen3ForCausalLM(cfg).eval()


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "experimental"
    shutil.copytree(FOLDER / "data" / "inputs", root / "data" / "inputs")
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    return root


def test_a_run_and_its_read_on_four_papers(tiny_model, data_root):
    run_dir = _script("run").main(["--limit", "4"], model=tiny_model, tokenizer=ByteTokenizer())
    assert data_root in run_dir.parents and is_finished(run_dir)
    card = read_run_card(run_dir)
    rows = list(iter_jsonl_resume(run_dir / "rows.jsonl"))
    assert card["written"] == {"rows": len(rows), "papers": 4} and card["controls"]["asked"] == 3
    assert len(rows) == 4 * 2 * (1 + 3) and len({r["example_id"] for r in rows}) == len(rows)       # 4 papers, 2 sides, own + 3 controls
    assert all(r["n_tokens"] == len(r["title_logps"]) == len(r["title"].encode("utf-8")) for r in rows)
    own = [r for r in rows if r["own_title"]]
    assert len(own) == 8 and all(r["title_id"] == r["paper_id"] for r in own)
    by_side = {(r["paper_id"], r["side"]): r for r in own}
    assert all(by_side[(p, "gold")]["candidate_text"] != by_side[(p, "greedy")]["candidate_text"] for p, _ in by_side)
    assert {f["file"].rsplit("/", 1)[-1] for f in card["inputs"]} == {"pairs_tune_v3.jsonl", "bipo_forward_epoch0.jsonl", "titles_build_tune.jsonl"}

    out = _script("read").main(["--run", run_ref(run_dir)])
    assert is_finished(out) and read_run_card(out)["upstream_runs"] == [run_ref(run_dir)]
    papers = list(csv.DictReader(open(out / "papers.csv", encoding="utf-8")))
    assert len(papers) == 4 and all(float(p["D_R"]) == pytest.approx(float(p["R_own_gold"]) - float(p["R_own_greedy"])) for p in papers)
    summary = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert {"all"} <= {s["group"] for s in summary} and {"D_F", "D_R", "specific", "specific_tok"} <= {s["quantity"] for s in summary}
    assert len(list(csv.DictReader(open(out / "cross.csv", encoding="utf-8")))) == 24
    assert all(p["F_specific"] == "" for p in papers)                                       # no forward pass given

    question_of = lambda title, year: f"Q {year}: {title}\nA: "                              # noqa: E731
    with pytest.raises(Exception, match="x_text"):                                          # the own-title prompt must be the pairs file's
        _script("run_forward").main(["--reverse-run", run_ref(run_dir)], model=tiny_model, tokenizer=ByteTokenizer(), question_of=question_of)
    x_text = {p["paper_id"]: p["x_text"] for p in __import__("experimental.reverse_score.inputs", fromlist=["x"]).load_pairs(card["settings"])}
    by_title = {r["title"]: r["paper_id"] for r in own}
    question_of = lambda title, year: x_text[by_title[title]] if title in by_title else f"Q {year}: {title}\nA: "   # noqa: E731
    fwd = _script("run_forward").main(["--reverse-run", run_ref(run_dir)], model=tiny_model, tokenizer=ByteTokenizer(), question_of=question_of)
    frows = list(iter_jsonl_resume(fwd / "rows.jsonl"))
    assert is_finished(fwd) and [r["example_id"] for r in frows] == [r["example_id"] for r in rows]
    assert all(r["n_tokens"] == len(r["candidate_text"].encode("utf-8")) + 1 and "question" not in r for r in frows)   # the answer and the end token
    assert read_run_card(fwd)["own_title_vs_saved"]["compared"] == 8
    both = _script("read").main(["--run", run_ref(run_dir), "--forward-run", run_ref(fwd)])
    papers = list(csv.DictReader(open(both / "papers.csv", encoding="utf-8")))
    assert both != out and all(float(p["F_specific"]) == pytest.approx(float(p["D_F"]) - float(p["D_F_ctrl"])) for p in papers)
