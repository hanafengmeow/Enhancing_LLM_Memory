"""llm/batching.py: padding on either side, position ids from the mask, the assistant turn's index."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm.batching import (  # noqa: E402
    TURN_START_TOKEN, assistant_starts, last_index, pad_rows, pad_token_id, position_ids_of, token_ids,
)

ASSISTANT_TURN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_pad_rows_left_and_right():
    rows, pad = [[1, 2, 3], [4], []], 9
    ids, mask = pad_rows(rows, pad, "left")
    assert ids.tolist() == [[1, 2, 3], [9, 9, 4], [9, 9, 9]] and mask.tolist() == [[1, 1, 1], [0, 0, 1], [0, 0, 0]]
    ids, mask = pad_rows(rows, pad, "right")
    assert ids.tolist() == [[1, 2, 3], [4, 9, 9], [9, 9, 9]] and mask.tolist() == [[1, 1, 1], [1, 0, 0], [0, 0, 0]]
    assert ids.dtype == mask.dtype == torch.long
    with pytest.raises(ValueError):
        pad_rows(rows, pad, "middle")


def test_position_ids_count_real_tokens_only():
    left = torch.tensor([[1, 1, 1], [0, 0, 1]])
    assert position_ids_of(left).tolist() == [[0, 1, 2], [0, 0, 0]]        # pads: 0, like generate
    right = torch.tensor([[1, 1, 1], [1, 1, 0]])
    assert position_ids_of(right).tolist() == [[0, 1, 2], [0, 1, 0]]


def test_last_index():
    assert last_index([5, 7, 5, 8], 5) == 2 and last_index([5, 7], 9) == -1 and last_index([], 1) == -1


def test_pad_id_differs_from_the_end_of_turn_id(tokenizer):
    assert pad_token_id(tokenizer) == tokenizer.pad_token_id != tokenizer.eos_token_id


def test_assistant_turn_starts_at_its_im_start(tokenizer, prompt, prompts):
    rows = [token_ids(tokenizer, t) for t in (prompt, *prompts)]
    starts = assistant_starts(tokenizer, rows)
    tid = tokenizer.convert_tokens_to_ids(TURN_START_TOKEN)
    for row, s in zip(rows, starts):
        assert row[s] == tid and tid not in row[s + 1:]                  # the last turn of the prompt
        assert tokenizer.decode(row[s:]) == ASSISTANT_TURN and len(row) - s == 7
    assert assistant_starts(tokenizer, [token_ids(tokenizer, "short text")]) == [-1]
