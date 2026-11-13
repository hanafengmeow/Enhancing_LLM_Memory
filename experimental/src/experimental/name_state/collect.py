"""The GPU step of name_state: each chosen answer is read once after its open question (teacher forcing, nothing is
generated), and for every segment between semicolons the hidden state at the segment's last token is kept at the
asked layers, with the log probability of every answer token.

One row per answer: its token ids and their log probabilities (the end-of-turn token last, as BiPO scores an answer),
its segments (text, character span, first and last token) and where their states are in the run's state files. The
states keep the model's dtype; a non-finite value is refused. Layer l is ``hidden_states[l]``: the output of decoder
block l (1 .. the number of blocks); 0 would be the embeddings and is refused.
"""

from __future__ import annotations

import torch

from shared_core.llm.batching import TURN_END_TOKEN, pad_rows, pad_token_id, position_ids_of, token_ids

from .spans import segments, token_span, tokens_with_offsets


def prepare(tokenizer, answers: list[dict], questions: dict[str, str]) -> list[dict]:
    """Each answer with its token ids (question, then answer, then the end-of-turn token) and its segments' tokens."""
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    if not isinstance(end, int) or end < 0:
        raise ValueError(f"the tokenizer has no {TURN_END_TOKEN} token")
    out = []
    for a in answers:
        q_ids = token_ids(tokenizer, questions[a["paper_id"]])
        a_ids, offsets = tokens_with_offsets(tokenizer, a["text"])
        if not q_ids or not a_ids:
            raise ValueError(f"{a['answer_id']}: an empty question or answer")
        segs = []
        for k, s in enumerate(segments(a["text"])):
            first, last = token_span(offsets, s["char_start"], s["char_end"])
            segs.append({**s, "segment": k, "token_first": first, "token_last": last})
        out.append({"answer_id": a["answer_id"], "paper_id": a["paper_id"], "question_ids": q_ids,
                    "answer_ids": a_ids + [end], "segments": segs})
    return out


@torch.inference_mode()
def read_batch(model, tokenizer, batch: list[dict], layers: list[int]) -> tuple[list[dict], torch.Tensor]:
    """``(rows, states)`` of one batch of prepared answers: a row per answer (answer_id, paper_id, n_question_tokens,
    answer_token_ids, token_logps, segments) and ``states`` ``[segments of the batch, len(layers), d]`` in the order of
    the rows' segments, on the CPU in the model's dtype."""
    if model.training:
        raise ValueError("read_batch requires model.eval()")
    n_blocks = model.config.num_hidden_layers
    if not layers or any(not isinstance(l, int) or l < 1 or l > n_blocks for l in layers):
        raise ValueError(f"layers must be block numbers 1..{n_blocks}, got {layers}")
    device = model.get_input_embeddings().weight.device
    ids, mask = pad_rows([b["question_ids"] + b["answer_ids"] for b in batch], pad_token_id(tokenizer), side="right", device=device)
    out = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False, output_hidden_states=True)
    rows, states = [], []
    for i, b in enumerate(batch):
        q, n = len(b["question_ids"]), len(b["answer_ids"])
        logits = out.logits[i, q - 1:q + n - 1].float()
        targets = torch.tensor(b["answer_ids"], device=logits.device, dtype=torch.long)
        logps = logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
        if not torch.isfinite(logps).all():
            raise ValueError(f"{b['answer_id']}: a non-finite token log probability")
        for s in b["segments"]:
            position = q + s["token_last"]
            states.append(torch.stack([out.hidden_states[l][i, position] for l in layers]).cpu())
        rows.append({"answer_id": b["answer_id"], "paper_id": b["paper_id"], "n_question_tokens": q,
                     "answer_token_ids": b["answer_ids"], "token_logps": logps.cpu().tolist(), "segments": b["segments"]})
    d = model.config.hidden_size
    block = torch.stack(states) if states else torch.empty((0, len(layers), d), dtype=out.hidden_states[0].dtype)
    if not torch.isfinite(block.float()).all():
        raise ValueError("a non-finite hidden state in the batch")
    del out
    return rows, block
