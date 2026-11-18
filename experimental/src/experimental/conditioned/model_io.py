"""What the study reads from and adds to the frozen model.

Block numbering: block b is ``model.model.layers[b - 1]``; its output is ``hidden_states[b]`` (``hidden_states[0]`` is
the embeddings). The question's state is ``hidden_states[state_block]`` at the question's last token (the user turn's
last token before its ``<|im_end|>``): no answer token has been read. The push is added to the output of
``push_block`` from P1 on (the last prompt token, the "\\n\\n" after ``</think>``) at every later position, the
p1_and_generated positions of shared_core.llm.hooks.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from shared_core.llm.batching import TURN_END_TOKEN, TURN_START_TOKEN, last_index, pad_rows, pad_token_id, position_ids_of, token_ids


def question_token(tokenizer, ids: list[int]) -> int:
    """The index of the user turn's last token: the token before the ``<|im_end|>`` that precedes the assistant's
    ``<|im_start|>``."""
    a = last_index(ids, tokenizer.convert_tokens_to_ids(TURN_START_TOKEN))
    e = last_index(ids[:a], tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)) if a > 0 else -1
    if e < 1:
        raise ValueError("no user turn ending before the assistant turn")
    return e - 1


@torch.no_grad()
def question_states(model, tokenizer, questions: list[str], state_block: int, push_block: int,
                    batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(states [N, d] float32, p1_norms [N])``: each question's state at ``state_block`` (question_token), and the
    length of the unpushed state at ``push_block`` at P1 (the last prompt token), for the cap."""
    device = model.get_input_embeddings().weight.device
    states, norms = [], []
    for b in range(0, len(questions), batch_size):
        rows = [token_ids(tokenizer, q) for q in questions[b:b + batch_size]]
        ids, mask = pad_rows(rows, pad_token_id(tokenizer), "right", device)
        out = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False,
                    output_hidden_states=True)
        for i, r in enumerate(rows):
            states.append(out.hidden_states[state_block][i, question_token(tokenizer, r)].float())
            norms.append(out.hidden_states[push_block][i, len(r) - 1].float().norm())
        del out
    s, n = torch.stack(states), torch.stack(norms)
    if not (torch.isfinite(s).all() and torch.isfinite(n).all()):
        raise ValueError("a non-finite question state")
    return s, n


@contextmanager
def pushed(model, push_block: int, push_rows: torch.Tensor, starts: torch.Tensor):
    """Add ``push_rows[i]`` (``[R, d]``, with its gradient) to row i of the output of ``push_block`` at every position
    from ``starts[i]`` on (right-padded rows: positions are indexes)."""
    layer = model.model.layers[push_block - 1]

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        t = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        on = (t >= starts.to(hidden.device)[:, None]).unsqueeze(-1)
        out = hidden + on * push_rows.to(dtype=hidden.dtype, device=hidden.device)[:, None, :]
        return (out,) + tuple(output[1:]) if isinstance(output, tuple) else out

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
