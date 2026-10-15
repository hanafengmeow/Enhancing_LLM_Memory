"""Collecting the contrasts of one method for many papers, resumably (elm.stages.vectors.diffs)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import diffs  # noqa: E402
from elm.stages.vectors.methods import mc_contrast  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_collect_diffs_is_resumable_and_stores_bf16(tiny_model, tokenizer, five_papers, team_items, tmp_dir):
    items = team_items[0]
    data = diffs.collect_diffs(tiny_model, tokenizer, five_papers[:2], "c1", items, tmp_dir)
    assert data["diff"].shape == (2, N_LAYERS, HIDDEN) and data["diff"].dtype == torch.bfloat16
    assert data["paper_ids"] == [p["paper_id"] for p in five_papers[:2]] and data["method"] == "c1"
    first = data["diff"].clone()
    data = diffs.collect_diffs(tiny_model, tokenizer, five_papers[:3], "c1", items, tmp_dir)       # one more paper
    assert data["diff"].shape[0] == 3 and torch.equal(data["diff"][:2], first)
    loaded = diffs.load_collected(diffs.diffs_file(tmp_dir, "c1"))
    assert torch.equal(loaded["diff"], data["diff"]) and loaded["position"] == mc_contrast.POSITION and loaded["n_fallback"] == 0
    c = mc_contrast.contrast(tiny_model, tokenizer, five_papers[0], items[five_papers[0]["paper_id"]])
    assert torch.allclose(data["diff"][0].float(), (2 * (c["pos"] - c["neg"])).to(torch.bfloat16).float())
    assert diffs.pending(diffs.diffs_file(tmp_dir, "c1"), five_papers) == five_papers[3:]      # what a resume still computes
    assert diffs.pending(tmp_dir / "no_such_file.pt", five_papers[:2]) == five_papers[:2]
    with pytest.raises(ValueError, match="holds method"):                                            # another method, same file
        diffs.collect(tiny_model, tokenizer, five_papers[:1], "c2", items, diffs.diffs_file(tmp_dir, "c1"))


def test_collect_states_keeps_pos_neg_and_groups(tiny_model, tokenizer, five_papers, team_items, tmp_dir):
    papers = [{**five_papers[3], "group": "target"}, {**five_papers[4], "group": "control"}, {**five_papers[0], "paper_id": "nope"}]
    data = diffs.collect_states(tiny_model, tokenizer, papers, "c2", team_items[0], tmp_dir)
    assert data["pos"].shape == data["neg"].shape == (2, N_LAYERS, HIDDEN) and "diff" not in data
    assert data["groups"] == ["target", "control"] and data["skipped"] == ["nope"]
    assert diffs.states_file(tmp_dir).exists() and data["keep"] == ["pos", "neg"]
    assert diffs.pending(diffs.states_file(tmp_dir), papers) == []                             # a skipped paper is not pending
