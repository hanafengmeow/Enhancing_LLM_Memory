"""The study conditioned end to end on a tiny random Qwen3 model with the real tokenizer and the real pair files, in a
throwaway data root: both trainings write their epochs and modules, the generation covers every setting, the read
writes its tables, and a generation refuses a training of another kind."""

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

FOLDER = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.real_data


def _cache():
    for root in (FOLDER.parent, *FOLDER.parent.parents):
        c = root / ".cache" / "huggingface" / "hub"
        if (c / "models--Qwen--Qwen3-8B").exists():
            return c
    return None


def _script(name):
    spec = importlib.util.spec_from_file_location(f"conditioned_{name}", FOLDER / "scripts" / "conditioned" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def tok_and_model():
    cache = _cache()
    if cache is None:
        pytest.skip("needs the Qwen/Qwen3-8B tokenizer in a .cache/huggingface/hub above the repository")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=cache)
    cfg = transformers.AutoConfig.for_model("qwen3", vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                                            max_position_embeddings=2048, eos_token_id=tok.eos_token_id,
                                            pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    return tok, transformers.AutoModelForCausalLM.from_config(cfg).eval()


def test_train_generate_read(tmp_path, monkeypatch, tok_and_model):
    tok, model = tok_and_model
    root = tmp_path / "experimental"
    for sub in ("conditioned", "reverse_score", "name_state", "routes"):
        shutil.copytree(FOLDER / "data" / "inputs" / sub, root / "data" / "inputs" / sub)
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    text = (FOLDER / "config" / "conditioned.yaml").read_text()
    for a, b in (("state_block: 24", "state_block: 2"), ("push_block: 32", "push_block: 3"), ("map_hidden: 256", "map_hidden: 8"),
                 ("epochs: 10 ", "epochs: 2 "), ("eval_epoch: 10", "eval_epoch: 2"), ("max_new_tokens: 96", "max_new_tokens: 6"),
                 ("warmup_steps: 100", "warmup_steps: 1"), ("gen_batch_size: 64", "gen_batch_size: 8")):
        assert a in text
        text = text.replace(a, b)
    exp = tmp_path / "conditioned.yaml"
    exp.write_text(text)
    train = _script("train")
    const = train.main(["--push", "constant", "--exp", str(exp), "--limit", "6"], model=model, tokenizer=tok)
    mapped = train.main(["--push", "map", "--exp", str(exp), "--limit", "6"], model=model, tokenizer=tok)
    for run in (const, mapped):
        assert is_finished(run) and (run / "modules" / "epoch_02.pt").exists()
        with open(run / "epochs.csv") as f:
            assert [r["epoch"] for r in csv.DictReader(f)] == ["1", "2"]
    assert all(p.grad is None for p in model.parameters())
    assert (mapped / "modules" / "epoch_00.pt").exists()
    gen = _script("generate")
    other = tmp_path / "other.yaml"
    other.write_text(text.replace("beta: 0.1 ", "beta: 9.9 ").replace("tag: known-rewritten", "tag: other-beta"))
    off = train.main(["--push", "constant", "--exp", str(other), "--limit", "6"], model=model, tokenizer=tok)
    with pytest.raises(Exception, match="differ in"):
        gen.main(["--constant-run", run_ref(off), "--map-run", run_ref(mapped), "--exp", str(exp), "--limit", "8"],
                 model=model, tokenizer=tok)
    with pytest.raises(Exception, match="complete map"):
        gen.main(["--constant-run", run_ref(const), "--map-run", run_ref(const), "--exp", str(exp), "--limit", "8"],
                 model=model, tokenizer=tok)
    g = gen.main(["--constant-run", run_ref(const), "--map-run", run_ref(mapped), "--exp", str(exp), "--limit", "8"],
                 model=model, tokenizer=tok)
    rows = list(iter_jsonl_resume(g / "rows.jsonl"))
    assert {r["setting"] for r in rows} >= {"base", "constant", "map", "map_random", "constant_random"}
    assert all(r["push_norm"] == 0.0 for r in rows if r["setting"] == "base")
    read = _script("read").main(["--run", run_ref(g)])
    with open(read / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert any(r["comparison"] == "map - constant" and r["stratum"] == "all" for r in summary)
    assert any(r["comparison"] == "map_matched - map_shuffled" and r["stratum"] == "all" for r in summary)
    assert all("recovered_ids" in r and "lost_ids" in r for r in summary)
    assert all("d_recall" in r and "d_jaccard" in r and "recall_pooled_a" in r for r in summary)
