"""The routes GPU step and its read, end to end on a tiny random Qwen3 model with the real Qwen3 tokenizer and the real
cohort file, in a throwaway data root: every paper gets every arm, no candidate carries the gold part, the run and its
read are complete, and the read's tables have one row per paper, arm and selector."""

import csv
import importlib.util
import os
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from shared_core.common import config                                   # noqa: E402
from shared_core.common.files import iter_jsonl_resume                  # noqa: E402
from shared_core.common.runs import is_finished, run_ref                # noqa: E402

FOLDER = Path(__file__).resolve().parents[2]                            # experimental/
pytestmark = pytest.mark.real_data


def _cache() -> Path | None:
    here = FOLDER.parent
    for root in (here, *here.parents):
        c = root / ".cache" / "huggingface" / "hub"
        if (c / "models--Qwen--Qwen3-8B").exists():
            return c
    return None


@pytest.fixture(scope="module")
def tok_and_model():
    cache = _cache()
    if cache is None:
        pytest.skip("needs the Qwen/Qwen3-8B tokenizer in a .cache/huggingface/hub above the repository")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=cache)
    cfg = transformers.AutoConfig.for_model("qwen3", vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                                            max_position_embeddings=2048, eos_token_id=tok.eos_token_id,
                                            pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    return tok, transformers.AutoModelForCausalLM.from_config(cfg).eval()


def _script(name):
    spec = importlib.util.spec_from_file_location(f"routes_{name}", FOLDER / "scripts" / "routes" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_run_and_read_end_to_end(tmp_path, monkeypatch, tok_and_model):
    tok, model = tok_and_model
    root = tmp_path / "experimental"
    for sub in ("routes", "name_state"):
        shutil.copytree(FOLDER / "data" / "inputs" / sub, root / "data" / "inputs" / sub)
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    exp = tmp_path / "routes.yaml"
    text = (FOLDER / "config" / "routes.yaml").read_text().replace("max_new_tokens: 96", "max_new_tokens: 12") \
        .replace("cue_tokens: 64", "cue_tokens: 8").replace("batch_size: 32", "batch_size: 8")
    exp.write_text(text)
    exp.with_name("other.yaml").write_text(text.replace("n_cues: 8", "n_cues: 7"))
    run = _script("run").main(["--exp", str(exp), "--limit", "3"], model=model, tokenizer=tok)
    assert is_finished(run)
    cands = list(iter_jsonl_resume(run / "candidates.jsonl"))
    assert len(cands) == 3 * 24 and {c["arm"] for c in cands} == {"ordinary", "starts", "cues"}
    assert all("gold" not in c and c["prompt_tokens"] > 0 for c in cands)
    starts = [c for c in cands if c["arm"] == "starts"]
    assert all(c["text"].startswith(c["start"]["text"].lstrip()) or c["text"].strip() for c in starts)
    judge = list(iter_jsonl_resume(run / "judge.jsonl"))
    assert {j["question"] for j in judge} <= {"two", "eight"} and all(j["labels"][0] == "gold" for j in judge)
    ordinary = [c for c in cands if c["arm"] == "ordinary"]
    assert all(c["finish_reason"] in ("stop", "length") and c["sample_index"] == c["candidate"] for c in ordinary)
    assert all(len(j["orders"]) == len(j["order_choices"]) and "tie" in j for j in judge)
    read = _script("read").main(["--run", run_ref(run)])
    assert is_finished(read)
    with open(read / "papers.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 3 * 4
    assert (read / "summary.csv").exists()

    again = _script("run").main(["--exp", str(exp), "--limit", "3", "--tag", "reuse", "--pools-from", run_ref(run)],
                                model=model, tokenizer=tok)
    reused = list(iter_jsonl_resume(again / "candidates.jsonl"))
    key = lambda c: (c["paper_id"], c["arm"], c["candidate"], c["text"])                # noqa: E731
    assert sorted(map(key, reused)) == sorted(map(key, cands))
    card = __import__("json").loads((again / "run.json").read_text())
    assert card["upstream_runs"] == [run_ref(run)] and any(e["file"].endswith("candidates.jsonl.gz") for e in card["inputs"])
    changed = root / "data" / "inputs" / "routes" / "papers_changed.jsonl"
    rows = (root / "data" / "inputs" / "routes" / "papers_v2.jsonl").read_text().splitlines()
    first = __import__("json").loads(rows[0])
    first["title"] = first["title"] + " (revised)"
    changed.write_text("\n".join([__import__("json").dumps(first)] + rows[1:]) + "\n")
    exp.with_name("changed.yaml").write_text(text.replace("routes/papers_v2.jsonl", "routes/papers_changed.jsonl"))
    with pytest.raises(Exception, match="asks another question"):
        _script("run").main(["--exp", str(exp.with_name("changed.yaml")), "--limit", "3", "--tag", "y",
                             "--pools-from", run_ref(run)], model=model, tokenizer=tok)
    with pytest.raises(Exception, match="other settings"):
        _script("run").main(["--exp", str(exp.with_name("other.yaml")), "--limit", "3", "--tag", "x", "--pools-from", run_ref(run)],
                            model=model, tokenizer=tok)


def test_prefix_pools_without_cues(tmp_path, monkeypatch, tok_and_model):
    """The all-bins form: no cue arm, each pool read at two sizes, choices at the smaller only, summary by band."""
    tok, model = tok_and_model
    root = tmp_path / "experimental"
    for sub in ("routes", "name_state"):
        shutil.copytree(FOLDER / "data" / "inputs" / sub, root / "data" / "inputs" / sub)
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    text = (FOLDER / "config" / "routes.yaml").read_text()
    for a, b in (("max_new_tokens: 96", "max_new_tokens: 8"), ("batch_size: 32", "batch_size: 8"), ("n_cues: 8", "n_cues: 0"),
                 ("prefix_ks: [8]", "prefix_ks: [4, 8]"), ("choice_ks: [8]", "choice_ks: [4]")):
        assert a in text
        text = text.replace(a, b)
    exp = tmp_path / "prefix.yaml"
    exp.write_text(text)
    run = _script("run").main(["--exp", str(exp), "--limit", "3"], model=model, tokenizer=tok)
    cands = list(iter_jsonl_resume(run / "candidates.jsonl"))
    assert {c["arm"] for c in cands} == {"ordinary@4", "ordinary@8", "starts@4", "starts@8"}
    assert sum(c["arm"] == "starts@4" for c in cands) == 12
    choices = list(iter_jsonl_resume(run / "choices.jsonl"))
    assert {c["arm"] for c in choices} <= {"ordinary@4", "starts@4"}
    read = _script("read").main(["--run", run_ref(run)])
    with open(read / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert {r["band"] for r in summary} >= {"all", "<=32"}
    assert not any(r["arm"] == "starts@8" and r["selector"] == "choice" for r in summary)     # never asked at 8 here
    with open(read / "direct.csv") as f:
        direct = list(csv.DictReader(f))
    assert {r["comparison"] for r in direct} == {"starts@4 - ordinary@4", "starts@8 - ordinary@8"}
