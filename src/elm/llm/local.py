"""A model loaded in this process: load it, read letter probabilities, generate, score
continuations, read hidden states.

Everything here needs ``torch`` and ``transformers`` and is meant to run on a
GPU (the cluster or Colab); the tests use a tiny random model on the CPU.

Note on tokenisation: every ``prompt_text`` passed in is already wrapped in
the chat template (see ``llm.chat.render_chat``), so we tokenise with
``add_special_tokens=False`` -- the template already contains any special
start tokens the model wants.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common.config import load_config, model_spec


# ── loading ──────────────────────────────────────────────────────────────────

def load_model(hf_id: str | None = None, dtype: str | torch.dtype | None = None):
    """Load a causal LM (default: the model of base.yaml -> model.default) in bfloat16 across the
    available GPUs. Returns (model, tokenizer)."""
    cfg = load_config()["model"]
    hf_id = hf_id or model_spec()["hf_id"]
    dtype = dtype or cfg.get("dtype", "bfloat16")
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch_dtype, device_map="auto")
    model.eval()
    return model, tokenizer


def _encode(tokenizer, text: str, device) -> dict:
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)


def _token_ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


# ── letter probabilities (multiple choice) ───────────────────────────────────

def letter_token_ids(tokenizer, letters) -> dict[str, list[int]]:
    """Token ids for each letter, both as ``"A"`` and ``" A"``.

    The first token the assistant produces may or may not carry a leading
    space, so we read both. Only single-token encodings are kept.
    """
    out: dict[str, list[int]] = {}
    for letter in letters:
        ids = []
        for variant in (letter, " " + letter):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        if not ids:
            raise ValueError(f"no single-token encoding for letter {letter!r}")
        out[letter] = ids
    return out


@torch.no_grad()
def letter_probs(model, tokenizer, prompt_text: str, letters):
    """One forward pass; softmax over the LAST position; sum the probability
    of each letter's token ids. Returns ``(probs_dict, argmax_letter)``.

    ``probs_dict`` values do not sum to 1 (the rest of the vocabulary is left
    out); close to 1 means the model is answering with a letter as asked.
    """
    ids = letter_token_ids(tokenizer, letters)
    enc = _encode(tokenizer, prompt_text, model.device)
    logits = model(**enc).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    letter_p = {L: float(sum(probs[i].item() for i in ids[L])) for L in letters}
    chosen = max(letter_p, key=letter_p.get)
    return letter_p, chosen


# ── greedy generation (open question) ────────────────────────────────────────

@torch.no_grad()
def generate_greedy(model, tokenizer, prompt_text: str, max_new_tokens: int | None = None) -> str:
    """Greedy decoding (same as the old team's stage 1). Returns only the new text."""
    max_new_tokens = max_new_tokens or int(load_config()["model"]["max_new_tokens"])
    enc = _encode(tokenizer, prompt_text, model.device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False, temperature=None, top_p=None, top_k=None,
        pad_token_id=pad_id,
    )
    new_tokens = out[0, enc["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ── log-probability of a given continuation (teacher forcing) ────────────────

@torch.no_grad()
def continuation_logprobs(model, tokenizer, prompt_text: str, continuations: list[str],
                          batch_size: int = 8) -> list[tuple[float, float, int]]:
    """``(total, mean, n_tokens)`` for each continuation of the same prompt.

    Each ``prompt + continuation`` is tokenised as one string; the prompt's
    own tokens must come out unchanged (checked), the rest are scored: the sum
    (and the mean) of ``log p(token_i | prompt, tokens_<i)``. No end-of-turn
    token is appended, so "how the answer ends" is not scored. Several
    continuations are run in one padded batch (right padding; the padded
    positions are ignored).
    """
    prompt_ids = _token_ids(tokenizer, prompt_text)
    seqs, n_cont = [], []
    for c in continuations:
        ids = _token_ids(tokenizer, prompt_text + c)
        if ids[:len(prompt_ids)] != prompt_ids:   # the join changed the prompt's last token: fall back
            ids = prompt_ids + _token_ids(tokenizer, c)
        seqs.append(ids)
        n_cont.append(len(ids) - len(prompt_ids))

    out: list[tuple[float, float, int]] = [None] * len(seqs)  # type: ignore[list-item]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        max_len = max(len(seqs[i]) for i in idx)
        input_ids = torch.full((len(idx), max_len), pad, dtype=torch.long)
        attention = torch.zeros((len(idx), max_len), dtype=torch.long)
        for row, i in enumerate(idx):
            input_ids[row, :len(seqs[i])] = torch.tensor(seqs[i])
            attention[row, :len(seqs[i])] = 1
        logits = model(input_ids=input_ids.to(model.device), attention_mask=attention.to(model.device)).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        for row, i in enumerate(idx):
            n = n_cont[i]
            if n == 0:
                out[i] = (0.0, float("nan"), 0)
                continue
            # token t is predicted at position t-1
            positions = torch.arange(len(prompt_ids) - 1, len(seqs[i]) - 1)
            targets = input_ids[row, len(prompt_ids):len(seqs[i])].to(logp.device)
            tok_lp = logp[row, positions.to(logp.device), targets]
            total = float(tok_lp.sum())
            out[i] = (total, total / n, n)
    return out


# ── hidden states ────────────────────────────────────────────────────────────

@torch.no_grad()
def last_token_states(model, tokenizer, texts: list[str]) -> torch.Tensor:
    """Hidden state of the LAST token of each text at every layer: ``[n_texts, n_layers, d]``
    (float32, on the CPU, so it can be stored and averaged later).

    ``hidden_states[0]`` is the embedding output, so it is skipped: entry ``L``
    of the layer axis is the output of ``model.model.layers[L]``. Several texts
    run as one left-padded batch, which puts every text's last token at position -1.
    """
    enc = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False)
    out = model(**enc.to(model.device), output_hidden_states=True)
    return torch.stack([h[:, -1, :] for h in out.hidden_states[1:]], dim=1).float().cpu()
