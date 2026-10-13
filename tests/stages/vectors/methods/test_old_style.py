"""The old team's construction (elm.stages.vectors.methods.old_style)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors.methods.old_style import old_style, p1_states  # noqa: E402
from elm.stages.vectors.report import norms_table  # noqa: E402


def test_old_style_and_norms_table():
    pos, neg = torch.ones(3, 2, 4), torch.zeros(5, 2, 4)
    v = old_style(pos, neg)
    assert torch.equal(v, torch.ones(2, 4))
    t = norms_table({"a": v, "b": 2 * v})
    assert list(t.columns) == ["a", "b"] and t.loc[1, "b"] == pytest.approx(4.0)


def test_p1_states_one_row_per_paper(tiny_model, tokenizer, papers):
    h = p1_states(tiny_model, tokenizer, papers, batch_size=2)
    assert h.shape == (len(papers), 3, 32) and h.dtype == torch.float32
    assert p1_states(tiny_model, tokenizer, []).numel() == 0
