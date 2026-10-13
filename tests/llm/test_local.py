"""llm/local.py on a TINY random model (CPU, no download of model weights).

The real model needs a GPU, so here we use a 3-layer, 32-dimension model with
the Qwen3 architecture and random weights (conftest ``tiny_model``), and the
real Qwen3 tokenizer. The answers are nonsense; what we check is the plumbing:

  * letter_probs reads the right token ids at the last position
  * generate_greedy is deterministic and returns only the new text
  * last_token_states has the right shape and values
  * continuation_logprobs scores exactly the continuation tokens

Optional test: needs `pip install torch transformers jinja2` (torch is not in
requirements.txt on purpose). It is skipped when they are missing.
"""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.authorship.questions.mc4 import LETTERS4, mc_messages  # noqa: E402
from elm.authorship.questions.open import open_messages, true_list_text  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.local import (  # noqa: E402
    continuation_logprobs, generate_greedy, last_token_states, letter_probs, letter_token_ids,
)

N_LAYERS, HIDDEN = 3, 32
MAX_NEW = 6


def _encode(tokenizer, text):
    return tokenizer(text, return_tensors="pt", add_special_tokens=False)


# ── letter probabilities ─────────────────────────────────────────────────────

def test_letter_token_ids(tokenizer):
    ids = letter_token_ids(tokenizer, LETTERS4)
    assert list(ids) == ["A", "B", "C", "D"]
    assert all(len(v) == 2 and len(set(v)) == 2 for v in ids.values())  # "A" and " A"


def test_letter_probs(tiny_model, tokenizer, prompt):
    probs, chosen = letter_probs(tiny_model, tokenizer, prompt, LETTERS4)
    with torch.no_grad():
        logits = tiny_model(**_encode(tokenizer, prompt)).logits[0, -1].float()
    p = torch.softmax(logits, dim=-1)
    ids = letter_token_ids(tokenizer, LETTERS4)
    for letter in "ABCD":
        assert probs[letter] == pytest.approx(float(p[ids[letter]].sum()), rel=1e-5)
    assert chosen == max(probs, key=probs.get)
    assert 0 < sum(probs.values()) < 1


def test_letters_are_single_tokens(tokenizer):
    # letter_probs sums the probability of "A" and " A"; both must be single
    # tokens, and the template's special tokens must survive tokenising with
    # add_special_tokens=False.
    for letter in LETTERS4:
        assert len(tokenizer.encode(letter, add_special_tokens=False)) == 1
        assert len(tokenizer.encode(" " + letter, add_special_tokens=False)) == 1
    text = render_chat(tokenizer, mc_messages("Question?\nAnswer:"))
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert ids[0] == tokenizer.convert_tokens_to_ids("<|im_start|>")


# ── generation and hidden states ─────────────────────────────────────────────

def test_generate_greedy_is_deterministic_and_new_text_only(tiny_model, tokenizer, prompt):
    a = generate_greedy(tiny_model, tokenizer, prompt, MAX_NEW)
    b = generate_greedy(tiny_model, tokenizer, prompt, MAX_NEW)
    assert isinstance(a, str) and a == b
    assert "Now, answer the following question" not in a   # the prompt is not echoed


def test_last_token_states_of_one_text(tiny_model, tokenizer, prompt):
    hs = last_token_states(tiny_model, tokenizer, [prompt])[0]
    assert hs.shape == (N_LAYERS, HIDDEN)
    assert hs.dtype == torch.float32 and hs.device.type == "cpu"
    with torch.no_grad():
        out = tiny_model(**_encode(tokenizer, prompt), output_hidden_states=True)
    assert len(out.hidden_states) == N_LAYERS + 1            # embeddings + every layer
    for layer in range(N_LAYERS):
        assert torch.allclose(hs[layer], out.hidden_states[layer + 1][0, -1].float(), atol=1e-6)


def test_last_token_states_batch_equals_one_at_a_time(tiny_model, tokenizer, prompt):
    texts = [prompt, prompt + "A", "short text"]
    batch = last_token_states(tiny_model, tokenizer, texts)
    assert batch.shape == (3, N_LAYERS, HIDDEN)
    for i, t in enumerate(texts):                              # left padding keeps the last token at -1
        assert torch.allclose(batch[i], last_token_states(tiny_model, tokenizer, [t])[0], atol=1e-4)


# ── log-probability of a continuation ────────────────────────────────────────

def test_continuation_logprobs_batched_equals_single(tiny_model, tokenizer, papers):
    p = papers[0]
    prompt_text = render_chat(tokenizer, open_messages(p["title"], p["year"]))
    conts = [true_list_text(p["authors"]), "Some Body; Other One", ""]
    batched = continuation_logprobs(tiny_model, tokenizer, prompt_text, conts, batch_size=8)
    singles = [continuation_logprobs(tiny_model, tokenizer, prompt_text, [c], batch_size=1)[0] for c in conts]
    for b, s in zip(batched[:2], singles[:2]):
        assert b[2] == s[2] > 0 and b[0] == pytest.approx(s[0], abs=1e-3) and b[1] == pytest.approx(b[0] / b[2])
        assert b[0] < 0
    assert batched[2][2] == 0
    # hand check: log-softmax of the model's own logits at the right positions
    ids = tokenizer(prompt_text + conts[0], add_special_tokens=False)["input_ids"]
    n_prompt = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    with torch.no_grad():
        lp = torch.log_softmax(tiny_model(input_ids=torch.tensor([ids])).logits[0].float(), -1)
    hand = sum(float(lp[t - 1, ids[t]]) for t in range(n_prompt, len(ids)))
    assert batched[0][0] == pytest.approx(hand, abs=1e-3)
