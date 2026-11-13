"""The trainable vector on the tiny model: a zero vector changes nothing, the push reaches every position, sign 0 is off,
the gradient matches finite differences, the weights stay unchanged after a step, and only the vector takes a gradient."""

import pytest

torch = pytest.importorskip("torch")

from bipo.train.vector import SteeringVector, attached, freeze  # noqa: E402

IDS = torch.tensor([[11, 22, 33, 44, 55, 66]])


def layer_output(model, layer):
    out = {}
    h = model.model.layers[layer].register_forward_hook(
        lambda m, a, o: out.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    return out, h


def test_zero_vector_leaves_the_logits_exactly_unchanged(tiny_model):
    with torch.no_grad():
        base = tiny_model(input_ids=IDS).logits
        v = SteeringVector(tiny_model.config.hidden_size)
        with attached(tiny_model, 1, v):
            v.set_sign(1)
            pushed = tiny_model(input_ids=IDS).logits
    assert torch.equal(base, pushed)


def test_the_push_reaches_every_position_and_sign_zero_is_off(tiny_model):
    v = SteeringVector(tiny_model.config.hidden_size, init=torch.arange(32, dtype=torch.float32) / 10)
    with torch.no_grad():
        plain, h = layer_output(tiny_model, 1)
        base = tiny_model(input_ids=IDS).logits
        h.remove()
        with attached(tiny_model, 1, v):
            pushed, h = layer_output(tiny_model, 1)      # registered after the push: sees the pushed output
            v.set_sign(-1)
            tiny_model(input_ids=IDS)
            h.remove()
            v.set_sign(0)
            off = tiny_model(input_ids=IDS).logits
    diff = pushed["h"] - plain["h"]                      # [1, 6, 32]: -v at each of the 6 positions
    assert diff.shape[1] == IDS.shape[1]
    assert torch.allclose(diff, -v.vec.detach().expand_as(diff), atol=1e-5)
    assert torch.equal(off, base)


def rms_norm_in_own_dtype(self, hidden_states):
    """Qwen3RMSNorm.forward without its cast to float32 (the same formula), so a float64 model stays float64 and finite
    differences at a step of 1e-6 are exact to many digits."""
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


def test_gradient_matches_finite_differences(make_model, monkeypatch):
    from transformers.models.qwen3 import modeling_qwen3
    monkeypatch.setattr(modeling_qwen3.Qwen3RMSNorm, "forward", rms_norm_in_own_dtype)
    model = make_model(torch.float64)
    freeze(model)
    torch.manual_seed(1)
    v = SteeringVector(32, init=torch.randn(32) * 0.1)
    v.vec.data = v.vec.data.double()
    target = torch.tensor([[22, 33, 44, 55, 66, 77]])

    def objective():
        logp = model(input_ids=IDS).logits.log_softmax(-1)
        return logp[0, :-1].gather(-1, target[0, 1:].unsqueeze(-1)).sum()

    with attached(model, 1, v):
        v.set_sign(1)
        objective().backward()
        grad = v.vec.grad.clone()
        eps = 1e-6
        with torch.no_grad():
            for i in (0, 7, 31):
                v.vec.data[i] += eps
                up = objective().item()
                v.vec.data[i] -= 2 * eps
                down = objective().item()
                v.vec.data[i] += eps
                assert grad[i].item() == pytest.approx((up - down) / (2 * eps), rel=1e-5, abs=1e-9)


def test_only_the_vector_learns_and_the_weights_stay_unchanged(tiny_model):
    before = {k: t.clone() for k, t in tiny_model.state_dict().items()}
    freeze(tiny_model)
    v = SteeringVector(32)
    opt = torch.optim.AdamW([v.vec], lr=0.1)
    with attached(tiny_model, 0, v):
        v.set_sign(1)
        loss = tiny_model(input_ids=IDS).logits[0, -1, 5]
        loss.backward()
        opt.step()
    assert all(p.grad is None for p in tiny_model.parameters())
    assert v.vec.grad is not None and v.vec.detach().abs().sum() > 0
    after = tiny_model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_bad_layer_shape_and_sign_are_refused(tiny_model):
    with pytest.raises(ValueError):
        with attached(tiny_model, 3, SteeringVector(32)):
            pass
    with pytest.raises(ValueError):
        SteeringVector(32, init=torch.zeros(31))
    with pytest.raises(ValueError):
        SteeringVector(32).set_sign(2)
