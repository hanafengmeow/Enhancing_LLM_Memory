"""CPU correctness tests: title-only likelihood and label-free matched controls.

The random tiny Qwen3 and byte tokenizer require no checkpoint or network access.
They test alignment and actual causal-model batching, not research effectiveness.
"""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from experimental.reverse_score.scoring import score_titles, select_control_titles


class ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 257

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return {"input_ids": [b + 1 for b in text.encode("utf-8")]}


@pytest.fixture(scope="module")
def tokenizer():
    return ByteTokenizer()


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(17)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=258, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=512, pad_token_id=0, eos_token_id=257,
        attention_dropout=0.0,
    ))
    return model.eval()


def example(i="a", **changes):
    return {"example_id": i, "candidate_text": "A. One; B. Two", "title": "A rare fact",
            "paper_id": "paper1", "candidate_role": "gold", **changes}


TEMPLATE = "Authors: {candidate}\nTitle:\n"


def test_matches_full_sequence_causal_loss_title_only(tiny_model, tokenizer):
    row = score_titles(tiny_model, tokenizer, [example()], template=TEMPLATE, batch_size=1)[0]
    ids = torch.tensor([row["prefix_token_ids"] + row["title_token_ids"]])
    labels = ids.clone()
    labels[:, :row["title_start"]] = -100
    with torch.inference_mode():
        prediction = tiny_model(input_ids=ids, labels=labels, use_cache=False)
    assert row["sum_logp"] == pytest.approx(-prediction.loss.item() * row["n_tokens"], abs=1e-5)
    assert row["mean_logp"] == pytest.approx(-prediction.loss.item(), abs=1e-6)
    assert row["title_token_ids"] == tokenizer("A rare fact")["input_ids"]
    assert row["n_tokens"] == len(row["title_logps"])
    assert tokenizer.eos_token_id not in row["title_token_ids"]
    first = prediction.logits[0, row["title_start"] - 1].float().log_softmax(-1)[row["title_token_ids"][0]]
    assert row["title_logps"][0] == pytest.approx(first.item(), abs=1e-6)
    assert row["candidate_role"] == "gold"
    assert all(parameter.grad is None for parameter in tiny_model.parameters())


def test_padding_and_batch_size_do_not_change_scores(tiny_model, tokenizer):
    rows = [example(), example("b", candidate_text="Longer Candidate; Another Name", title="Short"),
            example("c", candidate_text="Li", title="An extended title about rare knowledge")]
    batch = score_titles(tiny_model, tokenizer, rows, template=TEMPLATE, batch_size=3)
    singles = score_titles(tiny_model, tokenizer, rows, template=TEMPLATE, batch_size=1)
    assert [r["example_id"] for r in batch] == ["a", "b", "c"]
    for actual, single in zip(batch, singles):
        assert actual["title_logps"] == pytest.approx(single["title_logps"], abs=2e-6)


def test_boundary_convention_keeps_first_token_even_when_joint_tokenizer_merges(tokenizer):
    class MergingTokenizer(ByteTokenizer):
        def __call__(self, text, add_special_tokens=False):
            if text == "AT":
                return {"input_ids": [12]}
            return super().__call__(text, add_special_tokens=add_special_tokens)

    row = score_titles(UniformModel(), MergingTokenizer(),
                       [example(candidate_text="A", title="T")], template="{candidate}", batch_size=1)[0]
    assert row["title_start"] == 1
    assert row["title_token_ids"] == [ord("T") + 1]
    assert row["n_tokens"] == 1
    assert row["tokenization"] == "prefix_and_title_separately_no_special_tokens"


class UniformModel(torch.nn.Module):
    def __init__(self, nan_at=None):
        super().__init__()
        self.embeddings = torch.nn.Embedding(258, 4)
        self.config = SimpleNamespace(max_position_embeddings=512)
        self.nan_at = nan_at
        self.eval()

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, input_ids, **kwargs):
        logits = torch.zeros((*input_ids.shape, 258))
        if self.nan_at is not None:
            logits[:, self.nan_at] = float("nan")
        return SimpleNamespace(logits=logits)


def test_prefix_and_final_unscored_logits_do_not_enter_score(tokenizer):
    rows = [example(candidate_text="A", title="T")]
    # Prefix token at position 0 is unscored; title at position 2 is predicted at 1.
    row = score_titles(UniformModel(nan_at=0), tokenizer, rows, template="P{candidate}", batch_size=1)[0]
    assert row["sum_logp"] == pytest.approx(-torch.log(torch.tensor(258.)).item())
    row = score_titles(UniformModel(nan_at=2), tokenizer, rows, template="P{candidate}", batch_size=1)[0]
    assert row["n_tokens"] == 1
    with pytest.raises(ValueError, match="nonfinite"):
        score_titles(UniformModel(nan_at=1), tokenizer, rows, template="P{candidate}", batch_size=1)


@pytest.mark.parametrize("rows,template,batch,match", [
    ([], TEMPLATE, 1, "at least one"),
    ([example(), example()], TEMPLATE, 1, "duplicate"),
    ([example(title=" ")], TEMPLATE, 1, "title"),
    ([example(candidate_text="")], TEMPLATE, 1, "candidate_text"),
    ([example(sum_logp=0)], TEMPLATE, 1, "overwrites"),
    ([example()], "{candidate} {title}", 1, "exactly one"),
    ([example()], "{candidate}{candidate}", 1, "exactly one"),
    ([example()], "{candidate!r}", 1, "exactly one"),
    ([example()], TEMPLATE, 0, "positive integer"),
    ([example()], TEMPLATE, True, "positive integer"),
    ([example(title="T" * 513)], TEMPLATE, 1, "not truncated"),
])
def test_invalid_scoring_requests_fail(tokenizer, rows, template, batch, match):
    with pytest.raises(ValueError, match=match):
        score_titles(UniformModel(), tokenizer, rows, template=template, batch_size=batch)


def test_training_mode_is_refused(tokenizer):
    with pytest.raises(ValueError, match="model.eval"):
        score_titles(UniformModel().train(), tokenizer, [example()], template=TEMPLATE, batch_size=1)


def paper(i, **changes):
    return {"paper_id": str(i), "title": f"Title {i}", "field": "physics", "citation_bin": "0-2",
            "part": "build", **changes}


def test_controls_match_strata_exclude_self_and_use_no_labels():
    target = paper(0, part="tune")
    eligible = [paper(i, authors=[f"Author {i}"]) for i in range(1, 9)]
    pool = [target, *eligible, paper(9, title="  TITLE   0 "), paper(10, field="math"),
            paper(11, citation_bin="3-4")]
    selected = select_control_titles([target], pool, count=3, seed=42)
    assert len(selected["0"]) == 3
    assert set(selected["0"]) <= {str(i) for i in range(1, 9)}
    assert selected == select_control_titles([target], list(reversed(pool)), count=3, seed=42)
    altered_labels = [{**p, "authors": ["Changed"], "group": "unknown"} for p in pool]
    assert selected == select_control_titles([target], altered_labels, count=3, seed=42)
    changed = {tuple(select_control_titles([target], pool, count=3, seed=s)["0"]) for s in range(10)}
    assert len(changed) > 1


def test_control_selection_is_stable_to_target_order_and_shards():
    targets, pool = [paper(0), paper(1)], [paper(i) for i in range(10)]
    together = select_control_titles(targets, pool, count=3, seed=7)
    separate = {t["paper_id"]: select_control_titles([t], pool, count=3, seed=7)[t["paper_id"]] for t in targets}
    assert together == separate == select_control_titles(list(reversed(targets)), pool, count=3, seed=7)


def test_duplicate_titles_are_not_repeated_and_small_strata_do_not_relax():
    target = paper(0)
    pool = [paper(1), paper(2, title="title   1"), paper(3), paper(4, field="math")]
    selected = select_control_titles([target], pool, count=2, seed=1)["0"]
    assert len(set(selected) & {"1", "2"}) == 1
    assert "3" in selected
    with pytest.raises(ValueError, match="only 2 distinct eligible"):
        select_control_titles([target], pool, count=3, seed=1)


@pytest.mark.parametrize("targets,pool,match", [
    ([paper(0, part="test")], [paper(1)], "only build/tune"),
    ([paper(0)], [paper(1, part="test")], "only build/tune"),
    ([paper(0)], [paper(1), paper(1)], "duplicate"),
    ([paper(0), paper(0)], [paper(1)], "duplicate"),
    ([paper(0)], [paper(0, title="Changed"), paper(1)], "disagree"),
    ([paper(0)], [paper(1, field="")], "field"),
    ([], [paper(1)], "nonempty"),
])
def test_invalid_control_data_fail(targets, pool, match):
    with pytest.raises(ValueError, match=match):
        select_control_titles(targets, pool, count=1, seed=1)
