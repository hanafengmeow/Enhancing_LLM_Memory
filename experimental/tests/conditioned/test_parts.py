"""The study conditioned without the real model: the cap, the zero start, the push hook's positions and gradient, the
question token, the donors and the random directions."""

import pytest

torch = pytest.importorskip("torch")

from experimental.conditioned.evaluation import donors, random_unit                      # noqa: E402
from experimental.conditioned.model_io import pushed                                      # noqa: E402
from experimental.conditioned.pushes import ConstantPush, MapPush, capped, make_push      # noqa: E402


def test_cap_scales_only_long_pushes():
    v = torch.tensor([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])
    out = capped(v, 1.0)
    assert torch.allclose(out[0].norm(), torch.tensor(1.0)) and torch.equal(out[1], v[1]) and torch.equal(out[2], v[2])


def test_both_pushes_start_at_zero_and_take_a_gradient():
    s = torch.randn(3, 8)
    for m in (ConstantPush(8, 1.0), MapPush(8, 4, 1.0)):
        out = m(s)
        assert out.shape == (3, 8) and float(out.abs().max()) == 0.0
        (out.sum() + 1).backward()
        assert any(p.grad is not None for p in m.parameters())
    with pytest.raises(ValueError):
        make_push("vector", 8, 4, 1.0)


def test_pushed_adds_from_the_start_position_with_a_gradient():
    class Layer(torch.nn.Module):
        def forward(self, x):
            return (x,)

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(), Layer()])

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    m, x = M(), torch.zeros(2, 5, 3)
    push = torch.ones(2, 3, requires_grad=True)
    with pushed(m, 2, push, torch.tensor([1, 3])):
        out = m.model.layers[1](x)[0]
    assert out[0, 0].sum() == 0 and out[0, 1:].sum() == 12 and out[1, :3].sum() == 0 and out[1, 3:].sum() == 6
    out.sum().backward()
    assert push.grad.tolist() == [[4.0] * 3, [2.0] * 3]
    assert m.model.layers[1](x)[0].sum() == 0                     # the hook is gone after the block


def test_donors_and_random_units():
    papers = [{"paper_id": f"p{i}", "field": "f", "citation_bin": "0-2", "block_id": i % 2} for i in range(4)] + \
             [{"paper_id": "lone", "field": "g", "citation_bin": "0-2", "block_id": 9}]
    d = donors(papers, 11)
    assert d["lone"] is None and all(d[f"p{i}"] in {f"p{j}" for j in range(4) if j % 2 != i % 2} for i in range(4))
    assert d == donors(papers, 11)
    u = random_unit("p0", 16, 11)
    assert torch.allclose(u.norm(), torch.tensor(1.0)) and torch.equal(u, random_unit("p0", 16, 11))
    assert not torch.equal(u, random_unit("p1", 16, 11))


def test_constant_scaled_has_the_constants_direction_at_the_maps_length():
    from experimental.conditioned.evaluation import setting_pushes
    papers = [{"paper_id": f"p{i}", "field": "f", "citation_bin": "0-2", "block_id": i} for i in range(3)]
    states = torch.randn(3, 4)
    const = lambda s: torch.tensor([[3.0, 4.0, 0.0, 0.0]]).expand(s.shape[0], -1)            # noqa: E731
    mapping = lambda s: s * torch.tensor([[1.0], [2.0], [3.0]])                             # noqa: E731
    out = setting_pushes(papers, states, const, mapping, 11)["constant_scaled"]
    v = out["vectors"]
    assert out["rows"] == [0, 1, 2]
    assert torch.allclose(v / v.norm(dim=-1, keepdim=True), torch.tensor([[0.6, 0.8, 0.0, 0.0]]).expand(3, -1))
    assert torch.allclose(v.norm(dim=-1), mapping(states).norm(dim=-1))
