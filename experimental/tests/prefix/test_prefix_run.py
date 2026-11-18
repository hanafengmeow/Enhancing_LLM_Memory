"""The prefix GPU step and its read end to end on a tiny random Qwen3 with the real tokenizer and the real cohort file:
a routes run of the same tiny model makes the initial pool (so the eligibility check can hold), then the prefix run,
then the read; and a pool from another model's starts is refused."""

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


def _tiny(tok, seed):
    cfg = transformers.AutoConfig.for_model("qwen3", vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                                            max_position_embeddings=2048, eos_token_id=tok.eos_token_id,
                                            pad_token_id=tok.pad_token_id)
    torch.manual_seed(seed)
    return transformers.AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture(scope="module")
def tok():
    cache = _cache()
    if cache is None:
        pytest.skip("needs the Qwen/Qwen3-8B tokenizer in a .cache/huggingface/hub above the repository")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=cache)


def _script(study, name):
    spec = importlib.util.spec_from_file_location(f"{study}_{name}", FOLDER / "scripts" / study / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_prefix_run_and_read(tmp_path, monkeypatch, tok):
    model = _tiny(tok, 0)
    root = tmp_path / "experimental"
    for sub in ("prefix", "routes", "name_state"):
        shutil.copytree(FOLDER / "data" / "inputs" / sub, root / "data" / "inputs" / sub)
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    routes_exp = tmp_path / "routes.yaml"
    text = (FOLDER / "config" / "routes.yaml").read_text()
    for a, b in (("max_new_tokens: 96", "max_new_tokens: 12"), ("cue_tokens: 64", "cue_tokens: 8"),
                 ("batch_size: 32", "batch_size: 8"), ("n_cues: 8", "n_cues: 0")):
        assert a in text
        text = text.replace(a, b)
    lines = [l for l in text.splitlines() if not l.startswith("papers:")]
    routes_exp.write_text("\n".join(lines + ["papers: prefix/papers.jsonl"]) + "\n")
    pool = _script("routes", "run").main(["--exp", str(routes_exp), "--limit", "3"], model=model, tokenizer=tok)
    assert is_finished(pool)

    exp = tmp_path / "prefix.yaml"
    ptext = (FOLDER / "config" / "prefix.yaml").read_text()
    for a, b in (("pool_run: routes/2026-11-17_qwen3-32b_known-tune-all-bins", f"pool_run: {run_ref(pool)}"),
                 ("pool_arm: starts@32", "pool_arm: starts"), ("n_bank: 24", "n_bank: 6"), ("prefix_cap: 16", "prefix_cap: 4"),
                 ("m: 8 ", "m: 2 "), ("max_new_tokens: 96", "max_new_tokens: 12"), ("ordinary_from: 32", "ordinary_from: 8"),
                 ("batch_size: 32", "batch_size: 8")):
        assert a in ptext
        ptext = ptext.replace(a, b)
    exp.write_text(ptext)
    run = _script("prefix", "run").main(["--exp", str(exp), "--limit", "3"], model=model, tokenizer=tok)
    assert is_finished(run)
    bank = list(iter_jsonl_resume(run / "bank.jsonl"))
    assert len(bank) == 3 * 6 and {b["eligible"] for b in bank} == set(range(9, 15))
    assert all(b["action"] in ("delimiter", "eos", "cap") and "gold" not in b for b in bank)
    adds = list(iter_jsonl_resume(run / "additions.jsonl"))
    assert len(adds) == 3 * 3 * 2 and {a["policy"] for a in adds} == {"score", "novelty", "random"}
    costs = list(iter_jsonl_resume(run / "costs.jsonl"))
    assert all(c["ordinary"] >= c["score"] or c["ordinary_short"] for c in costs)
    assert all(c["random_unbanked_proxy"] < c["random"] for c in costs)
    assert all(b["first_key"] is None for b in bank if b["action"] == "cap" or b["split"])
    read = _script("prefix", "read").main(["--run", run_ref(run)])
    assert is_finished(read)
    with open(read / "questions.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 5 and all(r["new"] == "0" for r in rows if r["arm"] == "pool")
    with open(read / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert any(r["arm"] == "score - random" for r in summary)
    audit = [r for r in summary if r["kind"] == "audit" and r["band"] == "all"]
    assert len(audit) == 1 and audit[0]["ordinary_short"] != ""

    other = _tiny(tok, 1)                    # another model: its eligible starts are not the stored pool's
    with pytest.raises(Exception):
        _script("prefix", "run").main(["--exp", str(exp), "--limit", "3", "--tag", "other"], model=other, tokenizer=tok)
