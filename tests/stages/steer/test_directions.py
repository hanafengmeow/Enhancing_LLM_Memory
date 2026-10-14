"""The direction and strength of every setting (elm.stages.steer.directions): random draws, the vectors read
by kind from a toy vectors run, the sign and the layer, alpha_abs, and one push for a batch of settings."""

import pytest

torch = pytest.importorskip("torch")

from elm.common.runs import UpstreamError  # noqa: E402
from elm.stages.steer import directions as d  # noqa: E402
from elm.stages.steer.settings import Setting  # noqa: E402
from elm.stages.vectors.results import load_vectors, natural_norms  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_random_directions_are_unit_and_seeded():
    r = d.random_direction(7, N_LAYERS, HIDDEN)
    assert r.shape == (N_LAYERS, HIDDEN) and torch.allclose(r.norm(dim=-1), torch.ones(N_LAYERS), atol=1e-5)
    assert torch.equal(r, d.random_direction(7, N_LAYERS, HIDDEN)) and not torch.allclose(r, d.random_direction(8, N_LAYERS, HIDDEN))


def test_load_directions_reads_vectors_by_kind(toy):
    dirs = d.load_directions([str(toy.vectors)], "qwen3-0.6b", smoke=True)
    assert dirs.n_layers == N_LAYERS and dirs.d == HIDDEN and dirs.methods == ["c1"]
    assert dirs.typical == {0: 4.0, 1: 8.0, 2: 16.0}
    nat = natural_norms(toy.vectors, "mean")
    assert dirs.relative_norm == pytest.approx({L: nat[L] / dirs.typical[L] for L in range(N_LAYERS)})
    stored = {v["file"]: v["vector"] for v in load_vectors(toy.vectors)}
    real = Setting("real", "c1", "pca", 0, 1, 0.5, "p1_and_generated", -1)
    assert torch.allclose(dirs.vector(real), -stored["vectors_pca.pt"][1]) and dirs.alpha_abs(real) == pytest.approx(4.0)
    shuffled = Setting("shuffled", "c1", "mean", 2, 2, 0.25, "all", 1)
    assert torch.allclose(dirs.vector(shuffled), stored["vectors_shuffled2.pt"][2]) and dirs.alpha_abs(shuffled) == pytest.approx(4.0)
    random = Setting("random", "none", "none", 3, 0, 1.0, "all", 1)
    assert torch.allclose(dirs.vector(random), d.random_direction(3, N_LAYERS, HIDDEN)[0])
    with pytest.raises(KeyError, match="no stored vector"):
        dirs.vector(Setting("real", "c2", "mean", 0, 0, 1.0, "all", 1))
    with pytest.raises(UpstreamError, match="made with"):
        d.load_directions([str(toy.vectors)], "qwen3-32b", smoke=False)
    with pytest.raises(UpstreamError, match="at least one"):
        d.load_directions([], "qwen3-0.6b", smoke=True)


def test_one_push_for_a_batch_of_settings(toy):
    dirs = d.load_directions([str(toy.vectors)], "qwen3-0.6b", smoke=True)
    a = Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1)
    b = Setting("random", "none", "none", 1, 1, 2.0, "p1_and_generated", 1)
    steer = dirs.steer([a, b], repeats=3)
    assert steer.layer == 1 and steer.mode == "p1_and_generated" and steer.vectors.shape == (6, HIDDEN)
    assert steer.alpha_abs.tolist() == pytest.approx([4.0] * 3 + [16.0] * 3)
    assert torch.allclose(steer.vectors[0], dirs.vector(a)) and torch.allclose(steer.vectors[5], dirs.vector(b))
    with pytest.raises(ValueError, match="one layer"):
        dirs.steer([a, Setting("real", "c1", "mean", 0, 2, 0.5, "p1_and_generated", 1)])
