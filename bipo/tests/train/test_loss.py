"""The BiPO loss against numbers computed by hand (not by the code under test): the sum (not the mean) of the answer's
token log p, the sign of d, log 2 at v = 0, the worked example of loss.py, and the agree share."""

import math

import pytest

torch = pytest.importorskip("torch")

from bipo.train.loss import IGNORE, agree, bipo_loss, rewards, sequence_logps  # noqa: E402


def test_sequence_logps_sums_the_scored_tokens_only():
    # 1 row, 4 positions, vocab 3. Logits chosen so that log_softmax is known: uniform rows give log(1/3).
    logits = torch.zeros(1, 4, 3)
    logits[0, 1] = torch.tensor([math.log(2.0), 0.0, 0.0])      # p = (1/2, 1/4, 1/4) for the token at position 2
    labels = torch.tensor([[IGNORE, IGNORE, 0, 2]])              # position 0, 1: the prompt; 2 and 3: the answer
    # token at 2 is read at logit 1: log(1/2); token at 3 at logit 2 (uniform): log(1/3)
    expected = math.log(1 / 2) + math.log(1 / 3)
    assert sequence_logps(logits, labels).item() == pytest.approx(expected, abs=1e-6)


def test_sequence_logps_is_a_sum_not_a_mean():
    logits = torch.zeros(1, 5, 4)                                 # uniform: every scored token log(1/4)
    labels = torch.tensor([[IGNORE, 1, 1, 1, 1]])                 # 4 scored tokens
    assert sequence_logps(logits, labels).item() == pytest.approx(4 * math.log(1 / 4), abs=1e-6)


def test_padding_and_prompt_are_not_scored():
    logits = torch.zeros(2, 4, 4)
    a = sequence_logps(logits, torch.tensor([[IGNORE, 2, IGNORE, IGNORE], [IGNORE, 2, 3, IGNORE]]))
    assert a.tolist() == pytest.approx([math.log(1 / 4), 2 * math.log(1 / 4)], abs=1e-6)


@pytest.mark.parametrize("d", [1, -1])
def test_loss_is_log2_when_the_vector_changes_nothing(d):
    x = torch.tensor([-60.0, -12.5])
    y = torch.tensor([-25.0, -40.0])
    assert bipo_loss(x, y, x, y, d, 0.1).tolist() == pytest.approx([math.log(2)] * 2, abs=1e-7)


def test_worked_example_of_the_module_docstring():
    pol_pos, ref_pos = torch.tensor([-50.0]), torch.tensor([-60.0])
    pol_neg, ref_neg = torch.tensor([-28.0]), torch.tensor([-25.0])
    # margin = 0.1 * 10 - 0.1 * (-3) = 1.3
    assert bipo_loss(pol_pos, pol_neg, ref_pos, ref_neg, 1, 0.1).item() == pytest.approx(math.log1p(math.exp(-1.3)), abs=1e-6)
    assert bipo_loss(pol_pos, pol_neg, ref_pos, ref_neg, -1, 0.1).item() == pytest.approx(math.log1p(math.exp(1.3)), abs=1e-6)
    assert math.log1p(math.exp(-1.3)) == pytest.approx(0.2410, abs=1e-4)


def test_d_must_be_plus_or_minus_one():
    x = torch.tensor([0.0])
    with pytest.raises(ValueError):
        bipo_loss(x, x, x, x, 0, 0.1)


def test_rewards_and_agree():
    r = rewards(torch.tensor([-50.0, -70.0]), torch.tensor([-60.0, -60.0]), 0.1)
    assert r.tolist() == pytest.approx([1.0, -1.0])
    margin = torch.tensor([1.3, -0.4, 0.0])
    assert agree(margin, 1).tolist() == [True, False, False]
    assert agree(margin, -1).tolist() == [False, True, False]
