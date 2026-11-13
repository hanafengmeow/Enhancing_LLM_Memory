"""One step and the eval summary on the tiny model: at v = 0 the first step's loss is exactly log 2 for either d, the
first step moves nothing under the warm-up (its learning rate is 0, as in the authors' Trainer), later steps move only
the vector; the eval summary on hand-made numbers."""

import math

import pytest

torch = pytest.importorskip("torch")
from transformers import get_cosine_schedule_with_warmup  # noqa: E402

from bipo.train.loss import IGNORE  # noqa: E402
from bipo.train.steps import eval_logps, eval_summary, token_kl, train_step  # noqa: E402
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
        assert row["kl"] == 0.0 and row["hidden_norm"] > 0 and (row["rel_norm"], row["rel_norm_all"]) == (0.0, 0.0)
        assert [p["paper_id"] for p in per_pair] == ["p0", "p1", "p2"]
        assert all(p["logp_pos"] == pytest.approx(p["ref_logp_pos"], abs=1e-6) for p in per_pair)
        row2, _ = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, d, 0.1, 1.0)
        row3, per3 = train_step(tiny_model, tokenizer, v, opt, sched, PAIRS, d, 0.1, 1.0)
    assert row2["lr"] > 0 and v.vec.detach().abs().sum() > 0 and row2["v_norm"] > 0
    # step 3 runs with a non-zero vector: the policy (under d * v) and the reference (no vector) now differ
    assert all(abs(p["logp_pos"] - p["ref_logp_pos"]) > 1e-6 for p in per3) and row3["loss"] != pytest.approx(math.log(2))
    assert row3["kl"] > 0 and row3["rel_norm"] == pytest.approx(row3["v_norm"] / row3["hidden_norm"])
    assert row3["rel_norm_all"] == pytest.approx(row3["v_norm"] / row3["hidden_norm_all"])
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
    # +v moved log p(y+) by +10 and -1, log p(y-) by -3 and 0; -v moved y+ by -10 and 0, y- by +5 and 0
    assert (s["eval_dlogp_pos_plus"], s["eval_dlogp_neg_plus"]) == (pytest.approx(4.5), pytest.approx(-1.5))
    assert (s["eval_dlogp_pos_minus"], s["eval_dlogp_neg_minus"]) == (pytest.approx(-5.0), pytest.approx(2.5))
    assert "eval_kl_plus" not in s                                   # the plus rows carry no kl here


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


def test_token_kl_by_hand():
    # one row, vocab 2; the token at position 1 is read at logit 0: p = (0.5, 0.5) with the push, q = (0.8, 0.2) without
    lp = torch.zeros(1, 3, 2)
    lq = torch.zeros(1, 3, 2)
    lq[0, 0] = torch.tensor([math.log(0.8), math.log(0.2)])
    labels = torch.tensor([[IGNORE, 1, IGNORE]])
    total, count = token_kl(lp, lq, labels)
    expected = 0.5 * math.log(0.5 / 0.8) + 0.5 * math.log(0.5 / 0.2)
    assert total.item() == pytest.approx(expected, abs=1e-6) and count.tolist() == [1]


def layer_lengths(model, tokenizer, pairs, layer=1):
    """The lengths of the layer's output at every position of the pairs' batch, and the batch (no vector attached)."""
    from bipo.train.batches import pair_batch
    seen = {}
    h = model.model.layers[layer].register_forward_hook(
        lambda m, a, o: seen.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().float()))
    b = pair_batch(tokenizer, pairs)
    with torch.no_grad():
        model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
    h.remove()
    return seen["h"].norm(dim=-1), b


def test_the_step_s_two_hidden_lengths_are_medians_over_their_positions(tokenizer, tiny_model):
    """hidden_norm = the median over the last question token and the answer tokens (no end token, CAA's positions);
    hidden_norm_all = the median over every real token; both of the unpushed states, pads left out."""
    from bipo.train.batches import ALL, CAA_UNIT, position_masks
    freeze(tiny_model)
    pairs = [PAIRS[0], {**PAIRS[1], "y_neg": "C. Diaz1; D. Evans; E. Fox; G. Hu"}]
    lengths, b = layer_lengths(tiny_model, tokenizer, pairs)
    masks = position_masks(b["labels"], b["attention_mask"])
    assert (~b["attention_mask"].bool()).any()                                   # the batch has pads
    v = SteeringVector(32, init=torch.full((32,), 5.0))                          # a push that would change the lengths
    opt = torch.optim.AdamW([v.vec], lr=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 0, 10)
    with attached(tiny_model, 1, v):
        row, _ = train_step(tiny_model, tokenizer, v, opt, sched, pairs, 1, 0.1, 1.0)
    caa, every = float(lengths[masks[CAA_UNIT]].median()), float(lengths[masks[ALL]].median())
    assert caa != pytest.approx(every, rel=1e-6)                                 # the two definitions differ here
    assert row["hidden_norm"] == pytest.approx(caa, rel=1e-5) and row["hidden_norm_all"] == pytest.approx(every, rel=1e-5)
    assert v.norms == {}                                                         # read and emptied


def test_eval_kl_is_zero_without_a_vector_and_positive_with_one(tokenizer, tiny_model):
    zero, some = SteeringVector(32), SteeringVector(32, init=torch.full((32,), 0.2))
    with attached(tiny_model, 1, zero):
        rows = eval_logps(tiny_model, tokenizer, zero, PAIRS, 1, 2, with_kl=True)
    assert all(r["kl"] == 0.0 for r in rows) and set(zero.median_norms()) == {"caa_unit", "all"}
    with attached(tiny_model, 1, some):
        rows = eval_logps(tiny_model, tokenizer, some, PAIRS, 1, 2, with_kl=True)
    assert all(r["kl"] > 0 for r in rows)


def sharpen(model):
    """The tiny random model's next-token distributions are nearly flat, so KL(p || q) and KL(q || p) agree to 1e-6;
    larger output weights make them peaked and the two directions apart."""
    with torch.no_grad():
        model.lm_head.weight.mul_(200.0)


def test_the_step_kl_is_with_against_without_the_push_weighted_by_token(tokenizer, tiny_model):
    """The step's kl = KL(pushed || unpushed) summed over every scored token of the batch / their number (not the
    other direction, not a mean of per-row means); computed here from the two forwards before the step."""
    from bipo.train.steps import batch_forward
    sharpen(tiny_model)
    freeze(tiny_model)
    v = SteeringVector(32, init=torch.linspace(-3.0, 3.0, 32))
    pairs = [PAIRS[0], {**PAIRS[1], "y_neg": "C. Diaz1; D. Evans; E. Fox; G. Hu; I. Jo"}]     # rows of other lengths
    opt = torch.optim.AdamW([v.vec], lr=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 0, 10)
    with attached(tiny_model, 1, v), torch.no_grad():
        pushed, labels = batch_forward(tiny_model, tokenizer, v, pairs, -1)
        plain, _ = batch_forward(tiny_model, tokenizer, v, pairs, 0)
    forward_sum, n = token_kl(pushed, plain, labels)
    backward_sum, _ = token_kl(plain, pushed, labels)
    weighted = float(forward_sum.sum() / n.sum())
    assert abs(weighted - float(backward_sum.sum() / n.sum())) > 1e-4                 # the direction matters here
    assert abs(weighted - float((forward_sum / n).mean())) > 1e-5                     # and so does the weighting
    with attached(tiny_model, 1, v):
        row, _ = train_step(tiny_model, tokenizer, v, opt, sched, pairs, -1, 0.1, 1.0)
    assert row["kl"] == pytest.approx(weighted, rel=1e-4)


def test_eval_kl_per_pair_over_both_answers_and_its_direction(tokenizer, tiny_model):
    from bipo.train.steps import batch_forward
    sharpen(tiny_model)
    v = SteeringVector(32, init=torch.linspace(-3.0, 3.0, 32))
    pairs = [PAIRS[0], {**PAIRS[1], "y_neg": "C. Diaz1; D. Evans; E. Fox"}]
    with attached(tiny_model, 1, v), torch.no_grad():
        pushed, labels = batch_forward(tiny_model, tokenizer, v, pairs, 1)
        plain, _ = batch_forward(tiny_model, tokenizer, v, pairs, 0)
        rows = eval_logps(tiny_model, tokenizer, v, pairs, 1, 2, with_kl=True)
    total, n = token_kl(pushed, plain, labels)
    reverse, _ = token_kl(plain, pushed, labels)
    assert (total - reverse).abs().max() > 1e-3                      # the direction is visible on these numbers
    for i, r in enumerate(rows):                       # rows i (y+) and i + 2 (y-) belong to pair i
        assert r["kl"] == pytest.approx(float((total[i] + total[i + 2]) / (n[i] + n[i + 2])), rel=1e-4)
