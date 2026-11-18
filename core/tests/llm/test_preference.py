"""The shared preference loss: the module's worked example, log 2 at no push, the sign of d, and the rows' labels."""

import math

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.preference import IGNORE, agree, bipo_loss, sequence_logps   # noqa: E402


def test_worked_example_and_no_push():
    pos, neg = torch.tensor([-50.0]), torch.tensor([-28.0])
    rpos, rneg = torch.tensor([-60.0]), torch.tensor([-25.0])
    assert abs(float(bipo_loss(pos, neg, rpos, rneg, 1, 0.1)) - 0.2410) < 1e-4
    assert abs(float(bipo_loss(pos, neg, rpos, rneg, -1, 0.1)) - 1.5410) < 1e-4
    assert abs(float(bipo_loss(rpos, rneg, rpos, rneg, 1, 0.1)) - math.log(2)) < 1e-6
    assert bool(agree(torch.tensor([1.3]), 1)) and not bool(agree(torch.tensor([1.3]), -1))


def test_sequence_logps_reads_only_scored_tokens():
    logits = torch.zeros(1, 4, 3)
    logits[0, 1, 2] = 10.0                     # position 1 predicts token 2 with p near 1
    labels = torch.tensor([[IGNORE, IGNORE, 2, IGNORE]])
    out = float(sequence_logps(logits, labels))
    assert out == pytest.approx(float(torch.log_softmax(logits[0, 1], -1)[2]))
