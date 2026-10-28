"""The random control directions (from tests/stages/steer/test_settings.py)."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.stats import directions as st  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_random_directions_are_unit_and_seeded():
    r = st.random_direction(7, N_LAYERS, HIDDEN)
    assert r.shape == (N_LAYERS, HIDDEN) and torch.allclose(r.norm(dim=-1), torch.ones(N_LAYERS), atol=1e-5)
    assert torch.equal(r, st.random_direction(7, N_LAYERS, HIDDEN)) and not torch.allclose(r, st.random_direction(8, N_LAYERS, HIDDEN))
