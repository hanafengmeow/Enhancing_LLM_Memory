"""name_state's GPU step and its read, end to end on a tiny random model and the real copied inputs, in a throwaway
data root: every segment of every answer has its state row, the state files are one unbroken sequence, and the read
writes its tables."""

import csv
import importlib.util
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from shared_core.common import config                                            # noqa: E402
from shared_core.common.files import iter_jsonl_resume, read_jsonl               # noqa: E402
from shared_core.common.runs import is_finished, read_run_card, run_ref          # noqa: E402

from experimental.name_state.spans import segments                               # noqa: E402

FOLDER = Path(__file__).resolve().parents[2]                                     # experimental/
pytestmark = pytest.mark.real_data


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"name_state_{name}", FOLDER / "scripts" / "name_state" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ByteTokenizer:
    """One token per byte, with character offsets (ASCII and multi-byte characters alike): no checkpoint, no network."""
    pad_token_id, eos_token_id, chat_template = 0, 257, None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for i, ch in enumerate(text):
            for b in ch.encode("utf-8"):
                ids.append(b + 1)
                offsets.append((i, i + 1))
        return {"input_ids": ids, "offset_mapping": offsets} if return_offsets_mapping else {"input_ids": ids}

    def convert_tokens_to_ids(self, token):
        return 257 if token == "<|im_end|>" else -1


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(17)
    cfg = transformers.Qwen3Config(vocab_size=258, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                                   num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                                   pad_token_id=0, eos_token_id=257, attention_dropout=0.0)
    return transformers.Qwen3ForCausalLM(cfg).eval()


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "experimental"
    shutil.copytree(FOLDER / "data" / "inputs" / "name_state", root / "data" / "inputs" / "name_state")
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    return root


def test_a_run_and_its_read_on_the_first_answers(tiny_model, data_root, tmp_path):
    exp = tmp_path / "name_state_test.yaml"
    exp.write_text((FOLDER / "config" / "name_state.yaml").read_text(encoding="utf-8")
                   .replace("layers: [40, 44, 48, 52, 56, 60]", "layers: [2, 4]").replace("batch_size: 32", "batch_size: 7")
                   .replace("part_names: 20000", "part_names: 60").replace("folds: 5", "folds: 2")
                   .replace("probe_iters: 200", "probe_iters: 20").replace("auc_bootstrap: 500", "auc_bootstrap: 10"), encoding="utf-8")
    run_dir = _script("run").main(["--exp", str(exp), "--limit", "60"], model=tiny_model, tokenizer=ByteTokenizer())
    assert is_finished(run_dir) and data_root in run_dir.parents
    card = read_run_card(run_dir)
    rows = list(iter_jsonl_resume(run_dir / "rows.jsonl"))
    answers = read_jsonl(data_root / "data" / "inputs" / "name_state" / "answers.jsonl")[:60]
    assert [r["answer_id"] for r in rows] == [a["answer_id"] for a in answers]
    assert all([s["text"] for s in r["segments"]] == [s["text"] for s in segments(a["text"])] for r, a in zip(rows, answers))
    assert all(len(r["token_logps"]) == len(r["answer_token_ids"]) and r["answer_token_ids"][-1] == 257 for r in rows)
    state_rows = [s["state_row"] for r in rows for s in r["segments"]]
    assert state_rows == list(range(card["written"]["names"])) and card["written"]["state_files"] >= 2
    parts = [torch.load(p) for p in sorted(run_dir.glob("states_*.pt"))]
    assert sum(p["states"].shape[0] for p in parts) == len(state_rows) and parts[0]["states"].shape[1:] == (2, 32)
    assert parts[1]["first_row"] == parts[0]["states"].shape[0] and parts[0]["layers"] == [2, 4]
    # the stored state is the hidden state at the name's last token: recompute one by hand
    r = rows[0]
    s = r["segments"][-1]
    tok = ByteTokenizer()
    q = tok(next(p["question"] for p in read_jsonl(data_root / "data" / "inputs" / "name_state" / "papers.jsonl") if p["paper_id"] == r["paper_id"]))["input_ids"]
    ids = torch.tensor([q + r["answer_token_ids"]])
    with torch.inference_mode():
        hidden = tiny_model(input_ids=ids, output_hidden_states=True).hidden_states
    assert len(q) == r["n_question_tokens"]
    assert torch.allclose(parts[0]["states"][s["state_row"], 1].float(), hidden[4][0, len(q) + s["token_last"]].float(), atol=1e-4)

    out = _script("read").main(["--run", run_ref(run_dir), "--exp", str(exp)])
    assert is_finished(out) and read_run_card(out)["upstream_runs"] == [run_ref(run_dir)]
    names = list(csv.DictReader(open(out / "names.csv", encoding="utf-8")))
    assert names and {"kind", "probe_L2", "probe_L4", "mean_logp", "sample_count", "band"} <= set(names[0])
    assert {n["kind"] for n in names} <= {"true", "made_up"}
    table = list(csv.DictReader(open(out / "auc.csv", encoding="utf-8")))
    assert {"probe_L2", "probe_L4", "minus_position", "mean_logp", "sample_count"} == {t["score"] for t in table}
    assert list(csv.DictReader(open(out / "kinds.csv", encoding="utf-8")))
