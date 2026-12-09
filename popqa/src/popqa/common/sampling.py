"""Sampled answers to the open question, one seed per batch: copied from gen_select/src/gen_select/sample/sampling.py at
commit fd4b5768, unchanged (the user, 2026-12-09: popqa holds a copy, so gen_select stays untouched; docs/designdoc.md
"Code"). In ``batch_seed`` and SEED_RULE the second part of the key is a question's text id where gen-select had a paper
id (the same string format, so the same seed for the same key; code review, 2026-12-09).

gen-select's text follows. The
user's choice (2026-10-28, option A): the model library's own sampler (``model.generate(do_sample=True)``) in large
mixed batches, one seed per batch: ``batch_seed`` of the batch's first row (base seed, paper id, sample index), set
with ``torch.manual_seed`` right before that batch's ``generate``. With the same batch size and paper order a resumed
or repeated run forms the same batches, so it draws the same samples (up to the GPU's batch-dependent numerics, as
for greedy answers).

Every sampling argument is required (code.md: the settings come from the experiment file, the code holds no second
default). ``top_p`` / ``top_k`` None means no cut, and it is passed to ``generate`` as an explicit off value (top_p
1.0, top_k 0, min_p None), because Qwen3's own generation_config.json carries top_k 20 and top_p 0.95, which
``generate`` would otherwise use (``sampling_kwargs``).

Each answer also carries the model's log probability of every token it wrote, under the model's own next-token
distribution (before the temperature and the top-p / top-k cut: ``ChosenTokenLogp``, a logits processor that sees the
raw logits), and of the end token it stopped at, so Step 2's ranking by probability needs no new GPU run (this
experiment's requirement: designdoc.md).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from shared_core.llm.batching import pad_rows, pad_token_id, token_ids
from shared_core.llm.generation import Generated, decode_rows, stop_token_ids
from transformers import LogitsProcessor, LogitsProcessorList

TOP_P_OFF, TOP_K_OFF = 1.0, 0          # the values with which transformers adds no top-p / top-k cut
SEED_BITS = 63                         # torch.manual_seed takes a non-negative 64-bit integer
SEED_RULE = ("torch.manual_seed(int.from_bytes(sha256('<seed>:<text_id>:<sample_index>' of the batch's first row)[:8]) "
             ">> 1) right before each batch's generate; batches of batch_size rows in text order, each text's "
             "sample indices 0..n_samples-1 in order")


def batch_seed(base_seed: int, text_id: str, sample_index: int) -> int:
    """The seed of a batch whose first row is sample ``sample_index`` of the distinct question text ``text_id``
    (SEED_RULE). Example: ``batch_seed(42, "popqa:4222235", 0)`` is the same number in every run, on every machine."""
    digest = hashlib.sha256(f"{int(base_seed)}:{text_id}:{int(sample_index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> (64 - SEED_BITS)


def check_sampling(temperature, top_p, top_k) -> None:
    """Refuse values ``generate`` would take silently or that mean something else: a temperature that is not above
    0 (0 is greedy, which this is not), a top_p outside (0, 1], a top_k below 1."""
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not temperature > 0:
        raise ValueError(f"temperature must be a number above 0, got {temperature!r}")
    if top_p is not None and (isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1):
        raise ValueError(f"top_p must be null (no cut) or in (0, 1], got {top_p!r}")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise ValueError(f"top_k must be null (no cut) or an integer of at least 1, got {top_k!r}")


def sampling_kwargs(temperature: float, top_p: float | None, top_k: int | None) -> dict:
    """The decoding arguments given to ``generate``: sampling at ``temperature``; a top-p / top-k cut only when set
    (None: the explicit off value, so the model's own generation config cannot add one); no min-p. The values were
    checked when the experiment file was read (pipeline.load_experiment -> ``check_sampling``)."""
    return {"do_sample": True, "temperature": float(temperature),
            "top_p": TOP_P_OFF if top_p is None else float(top_p),
            "top_k": TOP_K_OFF if top_k is None else int(top_k), "min_p": None}


@dataclass
class SampledAnswer:
    """One sampled answer (``answer``: text, tokens, finish reason, end token) with ``token_logp``, the log p of each of
    its tokens under the model's own distribution, and ``end_logp``, that of the end token it stopped at (None when it
    was cut at max_new_tokens)."""

    answer: Generated
    token_logp: list[float]
    end_logp: float | None


class ChosenTokenLogp(LogitsProcessor):
    """Records the log p of each token ``generate`` chooses, under the logits as the model gave them: a processor runs
    before the temperature and the top-p / top-k cut (transformers adds those after every logits processor). At each
    step it keeps the log-softmax of the step's logits ([batch, vocab], one step at a time) and reads off the token
    chosen at the step before (the last column of ``input_ids``); ``finish`` reads the last step's."""

    def __init__(self):
        self.previous = None
        self.steps: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.previous is not None:
            self.steps.append(self.previous.gather(1, input_ids[:, -1:]).squeeze(1).cpu())
        self.previous = torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, new_tokens: torch.LongTensor) -> torch.Tensor:
        """``[batch, steps]``: the log p of every new token (``new_tokens``: generate's output after the prompt)."""
        if self.previous is not None and new_tokens.shape[1] > len(self.steps):
            self.steps.append(self.previous.gather(1, new_tokens[:, len(self.steps):len(self.steps) + 1]).squeeze(1).cpu())
        self.previous = None
        return torch.stack(self.steps, 1) if self.steps else torch.zeros((new_tokens.shape[0], 0))


@torch.no_grad()
def generate_sampled(model, tokenizer, prompts: list[str], *, seed: int, max_new_tokens: int, temperature: float,
                     top_p: float | None, top_k: int | None) -> list[SampledAnswer]:
    """One sampled answer per prompt (already in the chat template), all prompts in ONE left-padded batch, after
    ``torch.manual_seed(seed)``. Each answer is cut at the first end token, as the greedy answers are
    (shared_core.llm.generation.decode_rows), and carries the log p of its tokens and of its end token."""
    kwargs = sampling_kwargs(temperature, top_p, top_k)
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    input_ids, mask = pad_rows([token_ids(tokenizer, p) for p in prompts], pad_id, "left", model.device)
    record = ChosenTokenLogp()
    torch.manual_seed(int(seed))
    gen = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=int(max_new_tokens),
                         pad_token_id=pad_id, eos_token_id=sorted(stops), logits_processor=LogitsProcessorList([record]),
                         **kwargs)
    width = input_ids.shape[1]
    logp = record.finish(gen[:, width:]).tolist()
    out = []
    for answer, row in zip(decode_rows(gen, width, tokenizer, stops), logp):
        n = answer.n_tokens
        out.append(SampledAnswer(answer, [_short(x) for x in row[:n]],
                                 _short(row[n]) if answer.finish_reason == "stop" and n < len(row) else None))
    return out


def _short(x: float) -> float:
    """A float32 log p in its shortest form that reads back as the same float32 (numpy's unique repr): nothing is lost,
    and the about 10 extra digits a float32 gets as a Python float are not written."""
    return float(np.format_float_positional(np.float32(x), unique=True))
