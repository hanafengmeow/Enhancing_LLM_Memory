"""candidate_state's GPU pass and its read, end to end on a tiny random model and the real copied inputs, in a
throwaway data root: every candidate of the first papers is read, every segment has its state row, the stored state is
the hidden state at the name's last token, and the read picks one candidate per paper by every rule and scores it."""

import csv
import importlib.util
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from shared_core.authorship.metrics.panel import panel                           # noqa: E402
from shared_core.common import config                                            # noqa: E402
from shared_core.common.files import iter_jsonl_resume, read_jsonl               # noqa: E402
from shared_core.common.runs import is_finished, read_run_card, run_ref          # noqa: E402

from experimental.candidate_state import picking                                 # noqa: E402

FOLDER = Path(__file__).resolve().parents[2]                                     # experimental/
pytestmark = pytest.mark.real_data
N_PAPERS = 6


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"candidate_state_{name}", FOLDER / "scripts" / "candidate_state" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ByteTokenizer:
    """One token per byte, with character offsets: no checkpoint, no network (as name_state's test)."""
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
    for study in ("candidate_state", "name_state"):
        shutil.copytree(FOLDER / "data" / "inputs" / study, root / "data" / "inputs" / study)
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(root))
    return root


def test_a_run_and_its_read_on_the_first_papers(tiny_model, data_root, tmp_path):
    exp = tmp_path / "candidate_state_test.yaml"
    exp.write_text((FOLDER / "config" / "candidate_state.yaml").read_text(encoding="utf-8")
                   .replace("layers: [24, 26, 40, 48, 52, 56, 62]", "layers: [1, 3]").replace("batch_size: 32", "batch_size: 13")
                   .replace("part_names: 20000", "part_names: 300").replace("folds: 5", "folds: 2")
                   .replace("probe_iters: 200", "probe_iters: 20").replace("n_boot: 2000", "n_boot: 20"), encoding="utf-8")
    run_dir = _script("run").main(["--exp", str(exp), "--limit", str(N_PAPERS)], model=tiny_model, tokenizer=ByteTokenizer())
    assert is_finished(run_dir) and data_root in run_dir.parents
    inputs = data_root / "data" / "inputs"
    cands = list(iter_jsonl_resume(inputs / "candidate_state" / "candidates.jsonl"))
    first = sorted({c["paper_id"] for c in cands}, key=[c["paper_id"] for c in cands].index)[:N_PAPERS]
    expected = [c for c in cands if c["paper_id"] in first]
    rows = list(iter_jsonl_resume(run_dir / "rows.jsonl"))
    assert [r["answer_id"] for r in rows] == [c["answer_id"] for c in expected] and len(rows) == 32 * N_PAPERS
    card = read_run_card(run_dir)
    state_rows = [s["state_row"] for r in rows for s in r["segments"]]
    assert state_rows == list(range(card["written"]["names"])) and card["written"]["state_files"] >= 2
    parts = [torch.load(p) for p in sorted(run_dir.glob("states_*.pt"))]
    assert sum(p["states"].shape[0] for p in parts) == len(state_rows) and parts[0]["states"].shape[1:] == (2, 32)
    # the stored state is the hidden state at a name's last token: recompute one by hand
    r = rows[5]
    s = r["segments"][0]
    q = ByteTokenizer()(next(p["question"] for p in read_jsonl(inputs / "name_state" / "papers.jsonl") if p["paper_id"] == r["paper_id"]))["input_ids"]
    with torch.inference_mode():
        hidden = tiny_model(input_ids=torch.tensor([q + r["answer_token_ids"]]), output_hidden_states=True).hidden_states
    stored = torch.cat([p["states"] for p in parts])[s["state_row"], 0]
    assert torch.allclose(stored.float(), hidden[1][0, len(q) + s["token_last"]].float(), atol=1e-4)
    stored = torch.cat([p["states"] for p in parts])[s["state_row"], 1]
    assert torch.allclose(stored.float(), hidden[3][0, len(q) + s["token_last"]].float(), atol=1e-4)

    out = _script("read").main(["--run", run_ref(run_dir), "--exp", str(exp)])
    assert is_finished(out) and read_run_card(out)["upstream_runs"] == [run_ref(run_dir)]
    picks = list(csv.DictReader(open(out / "picks.csv", encoding="utf-8")))
    assert sorted(p["paper_id"] for p in picks) == sorted(first)
    papers = {p["paper_id"]: p for p in read_jsonl(inputs / "name_state" / "papers.jsonl")}
    by_id = {c["answer_id"]: c for c in expected}
    for p in picks:
        assert p["greedy_candidate"] == "0"
        all_picks = [*picking.BASE_PICKS, *picking.probe_picks(1), *picking.probe_picks(3)]
        for k in all_picks:                                  # each pick's M is the panel's M of the candidate it names
            c = by_id[f"{p['paper_id']}|{p[f'{k}_candidate']}"]
            assert int(p[f"{k}_m"]) == panel(papers[p["paper_id"]]["authors"], c["text"], c["finish_reason"])["m"]
        assert int(p["best_m"]) >= max(int(p[f"{k}_m"]) for k in all_picks)
        best_logp = max((c for c in expected if c["paper_id"] == p["paper_id"]), key=lambda c: (c["forward_mean"], -c["candidate"]))
        assert int(p["logp_token_candidate"]) == best_logp["candidate"]
    summary = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert summary[0]["part"] == "all" and summary[0]["band"] == "all" and int(summary[0]["papers"]) == N_PAPERS
    assert {"L1_minus_greedy", "L3_minus_model_choice_low", "L3_minus_shuffled", "model_choice_per100", "probe_mean_L3_per100"} <= set(summary[0])
    names = list(csv.DictReader(open(out / "names.csv", encoding="utf-8")))
    assert len(names) == len(state_rows) and all(n[k] not in ("", "nan") for n in names for k in ("probe_L1", "probe_L3", "shuffled1_L3"))
    assert {r["layer"] for r in csv.DictReader(open(out / "auc.csv", encoding="utf-8"))} == {"1", "3"}
