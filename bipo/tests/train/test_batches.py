"""The token rows: the question's tokens unscored, the answer and its end-of-turn token scored, right padding, y+ rows
before y- rows; a padded row gives the same log p as the row alone."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import TURN_END_TOKEN, token_ids  # noqa: E402

from bipo.train.batches import ALL, CAA_UNIT, answer_row, pair_batch, position_masks  # noqa: E402
from bipo.train.loss import IGNORE, sequence_logps  # noqa: E402

X = ("<|im_start|>system\nYou are a knowledgeable assistant.<|im_end|>\n<|im_start|>user\nWho are the authors of "
     "paper 0?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_answer_row_scores_the_answer_and_the_end_token_only(tokenizer):
    ids, labels = answer_row(tokenizer, X, "S. Wu; J. Park")
    q, a = token_ids(tokenizer, X), token_ids(tokenizer, "S. Wu; J. Park")
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    assert ids == q + a + [end]
    assert labels == [IGNORE] * len(q) + a + [end]


def test_pair_batch_order_and_padding(tokenizer):
    pairs = [{"x": X, "y_pos": "A. Lee", "y_neg": "Carl Diaz; Dora Evans; Eve F."},
             {"x": X, "y_pos": "B. Park; C. Ng", "y_neg": "D. Ok"}]
    b = pair_batch(tokenizer, pairs)
    assert b["input_ids"].shape[0] == 4
    rows = [answer_row(tokenizer, X, t) for t in ("A. Lee", "B. Park; C. Ng", "Carl Diaz; Dora Evans; Eve F.", "D. Ok")]
    for i, (ids, labels) in enumerate(rows):
        n = len(ids)
        assert b["input_ids"][i, :n].tolist() == ids and b["attention_mask"][i, :n].tolist() == [1] * n
        assert b["labels"][i, :n].tolist() == labels and (b["labels"][i, n:] == IGNORE).all()
        assert (b["attention_mask"][i, n:] == 0).all()


def test_a_padded_row_scores_as_the_row_alone(tokenizer, tiny_model):
    pairs = [{"x": X, "y_pos": "A. Lee", "y_neg": "Carl Diaz; Dora Evans; Eve Fox; Gil Hu"}]
    b = pair_batch(tokenizer, pairs)
    with torch.no_grad():
        both = sequence_logps(tiny_model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits, b["labels"])
        ids, labels = answer_row(tokenizer, X, "A. Lee")
        alone = sequence_logps(tiny_model(input_ids=torch.tensor([ids])).logits, torch.tensor([labels]))
    assert both[0].item() == pytest.approx(alone.item(), abs=1e-4)


def test_position_masks_name_their_positions(tokenizer):
    """CAA's unit = the last question token and the answer's tokens without the end token; all = every real token."""
    pairs = [{"x": X, "y_pos": "A. Lee", "y_neg": "Carl Diaz; Dora Evans"}]
    b = pair_batch(tokenizer, pairs)
    masks = position_masks(b["labels"], b["attention_mask"])
    q = len(token_ids(tokenizer, X))
    for row, text in enumerate(("A. Lee", "Carl Diaz; Dora Evans")):
        a = len(token_ids(tokenizer, text))
        assert masks[CAA_UNIT][row].nonzero().flatten().tolist() == list(range(q - 1, q + a))      # q-1 .. last answer token
        assert masks[ALL][row].nonzero().flatten().tolist() == list(range(q + a + 1))             # with the end token
    assert not masks[ALL][0, -1]                                                               # the shorter row's pad
