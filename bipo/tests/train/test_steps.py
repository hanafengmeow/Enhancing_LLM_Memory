"""One step and the eval summary on the tiny model: at v = 0 the first step's loss is exactly log 2 for either d, the
first step moves nothing under the warm-up (its learning rate is 0, as in the authors' Trainer), later steps move only
the vector; the eval summary on hand-made numbers."""

import math

import pytest

torch = pytest.importorskip("torch")
from transformers import get_cosine_schedule_with_warmup  # noqa: E402

from bipo.train.steps import eval_logps, eval_summary, train_step  # noqa: E402
from bipo.train.vector import SteeringVector, attached, freeze  # noqa: E402

X = ("<|im_start|>system\nYou are a knowledgeable assistant.<|im_end|>\n<|im_start|>user\nWho are the authors of "
     "paper 0?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
PAIRS = [{"paper_id": f"p{i}", "x": X.replace("paper 0", f"paper {i}"), "y_pos": f"A. Lee{i}", "y_neg": f"C. Diaz{i}; D. Evans"}
         for i in range(3)]


@pytest.mark.parametrize("d", [1, -1])
def test_first_step_is_log2_and_moves_nothing_then_the_vector_moves(tokenizer, tiny_model, d):
    freeze(tiny_model)
    v = SteeringVector(32)
    opt = torch.optim.AdamW([v.vec], lr=0.01, weight_decay=0.05)
    sched = get_cosine_schedule_with_warmup(opt, 2, 10)
    before = {k: t.clone() for k, t in tiny_model.state_dict().items()}
    with attached(tiny_model, 1, v):
        row, per_pair = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, d, 0.1, 1.0)
        assert row["loss"] == pytest.approx(math.log(2), abs=1e-6) and row["lr"] == 0.0
        assert v.vec.detach().abs().sum() == 0                       # lr 0 at the first step
        assert row["margin"] == pytest.approx(0, abs=1e-6) and row["agree"] == 0.0
        assert [p["paper_id"] for p in per_pair] == ["p0", "p1", "p2"]
        assert all(p["logp_pos"] == pytest.approx(p["ref_logp_pos"], abs=1e-6) for p in per_pair)
        row2, _ = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, d, 0.1, 1.0)
        row3, per3 = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, d, 0.1, 1.0)
    assert row2["lr"] > 0 and v.vec.detach().abs().sum() > 0 and row2["v_norm"] > 0
    # step 3 runs with a non-zero vector: the policy (under d * v) and the reference (no vector) now differ
    assert all(abs(p["logp_pos"] - p["ref_logp_pos"]) > 1e-6 for p in per3) and row3["loss"] != pytest.approx(math.log(2))
    assert all(torch.equal(before[k], t) for k, t in tiny_model.state_dict().items())


def test_eval_logps_in_batches_matches_one_batch(tokenizer, tiny_model):
    v = SteeringVector(32, init=torch.full((32,), 0.05))
    with attached(tiny_model, 1, v):
        one = eval_logps(tiny_model, tokenizer, v, PAIRS, 1, 8)
        two = eval_logps(tiny_model, tokenizer, v, PAIRS, 1, 2)
        zero = eval_logps(tiny_model, tokenizer, v, PAIRS, 0, 8)
    assert [r["paper_id"] for r in one] == ["p0", "p1", "p2"]
    assert all(a["logp_pos"] == pytest.approx(b["logp_pos"], abs=1e-4) for a, b in zip(one, two))
    assert any(abs(a["logp_pos"] - z["logp_pos"]) > 1e-4 for a, z in zip(one, zero))
    assert v.sign == 0


def test_eval_summary_by_hand():
    ref = [{"paper_id": "a", "logp_pos": -60.0, "logp_neg": -25.0}, {"paper_id": "b", "logp_pos": -10.0, "logp_neg": -10.0}]
    plus = [{"paper_id": "a", "logp_pos": -50.0, "logp_neg": -28.0}, {"paper_id": "b", "logp_pos": -11.0, "logp_neg": -10.0}]
    minus = [{"paper_id": "a", "logp_pos": -70.0, "logp_neg": -20.0}, {"paper_id": "b", "logp_pos": -10.0, "logp_neg": -10.0}]
    s = eval_summary(ref, plus, minus, 0.1)
    # plus margins 1.3 and -0.1; minus margins -1.0 - 0.5 = -1.5 and 0
    sp = lambda x: math.log1p(math.exp(-x))
    assert s["eval_loss_plus"] == pytest.approx((sp(1.3) + sp(-0.1)) / 2)
    assert s["eval_loss_minus"] == pytest.approx((sp(1.5) + sp(0.0)) / 2)
    assert s["eval_loss"] == pytest.approx((s["eval_loss_plus"] + s["eval_loss_minus"]) / 2)
    assert (s["eval_agree_plus"], s["eval_agree_minus"]) == (0.5, 0.5)


def test_the_gradient_is_clipped_to_its_maximum_length(tokenizer, tiny_model):
    freeze(tiny_model)
    v = SteeringVector(32, init=torch.full((32,), 0.3))
    opt = torch.optim.AdamW([v.vec], lr=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 0, 10)
    with attached(tiny_model, 1, v):
        row, _ = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, 1, 0.1, 1e-6)
    assert row["grad_norm"] > 1e-5                                   # the length before clipping, as recorded
    assert v.vec.grad.norm().item() == pytest.approx(1e-6, rel=1e-3)  # the gradient the optimizer used


@pytest.mark.parametrize("d", [1, -1])
def test_the_step_s_forward_runs_under_d_times_v(tokenizer, tiny_model, d):
    """The policy log p a step records are those of the pairs under d * v (the vector before the step), not +v."""
    freeze(tiny_model)
    v = SteeringVector(32, init=torch.linspace(-0.5, 0.5, 32))
    opt = torch.optim.AdamW([v.vec], lr=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 0, 10)
    with attached(tiny_model, 1, v):
        expected = eval_logps(tiny_model, tokenizer, v, PAIRS, d, 8)
        other = eval_logps(tiny_model, tokenizer, v, PAIRS, -d, 8)
        _, per_pair = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, d, 0.1, 1.0)
    for e, o, p in zip(expected, other, per_pair):
        assert p["logp_pos"] == pytest.approx(e["logp_pos"], abs=1e-4) and p["logp_neg"] == pytest.approx(e["logp_neg"], abs=1e-4)
        assert abs(p["logp_pos"] - o["logp_pos"]) > 1e-3
