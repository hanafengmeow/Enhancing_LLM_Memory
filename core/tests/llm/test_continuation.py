"""llm/continuation.py: the log-probability of fixed answer continuations (scheme A's readout,
docs/discussions/codex/design/2026-12-16_name_selection_ab.md sections 5 and 10). Every number is checked against a
plain reference forward of the whole sequence (prompt ids followed by label ids, one row, no padding). Tiny random
Qwen3, CPU."""

import hashlib
import json
import math

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from shared_core.common.config import CONFIG_DIR  # noqa: E402
from shared_core.llm.batching import token_ids  # noqa: E402
from shared_core.llm.chat import render_chat  # noqa: E402
from shared_core.llm.continuation import check_boundary, check_labels, label_logps_batch  # noqa: E402
from shared_core.llm.scoring import NonFiniteProbabilityError  # noqa: E402

ONE_TOKEN = {"yes": "Yes", "no": "No"}                          # Qwen3: [9454] and [2753], the fast path
MULTI = {"yes": "Yes, it is", "no": "No, it is not"}            # 4 and 5 tokens, the full-sequence path
SHARED_FIRST = {"yes": "Yes indeed", "no": "Yes not"}           # both start with the token "Yes"
MIXED = {"yes": "Yes", "no": "No, it is not"}                   # one label of one token: the full path for both
QUESTION = "Is Ann Lee one of the authors of 'A Study of Something' (2015)? Write only Yes or No."
MISTRAL_TEMPLATE = CONFIG_DIR / "chat_templates" / "mistral_small_3_2.jinja"


def _ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def _reference(model, tokenizer, prompt, label):
    """Per label token: log p(token | prompt, earlier label tokens), from one unpadded forward of the joined ids; and
    the softmax over the first answer position."""
    p, lab = token_ids(tokenizer, prompt), _ids(tokenizer, label)
    logits = model(input_ids=torch.tensor([p + lab])).logits[0].float()
    logp = torch.log_softmax(logits, dim=-1)
    return [float(logp[len(p) - 1 + k, t]) for k, t in enumerate(lab)], torch.softmax(logits[len(p) - 1], dim=-1)


@pytest.fixture()
def question(tokenizer):
    return render_chat(tokenizer, [{"role": "user", "content": QUESTION}])


# ── label checks ─────────────────────────────────────────────────────────────

def test_check_labels_returns_each_labels_own_ids(tokenizer):
    ids = check_labels(tokenizer, MULTI)
    assert list(ids) == ["yes", "no"]
    assert ids == {"yes": _ids(tokenizer, "Yes, it is"), "no": _ids(tokenizer, "No, it is not")}
    assert check_labels(tokenizer, ONE_TOKEN) == {"yes": [9454], "no": [2753]}


@pytest.mark.parametrize("labels", [{"yes": "", "no": "No"}, {"yes": "Yes", "no": ""}])
def test_check_labels_refuses_an_empty_label(tokenizer, labels):
    with pytest.raises(ValueError, match="empty"):
        check_labels(tokenizer, labels)


def test_check_labels_refuses_two_equal_labels(tokenizer):
    with pytest.raises(ValueError, match="equal|same"):
        check_labels(tokenizer, {"yes": "Yes", "no": "Yes"})


@pytest.mark.parametrize("labels", [{"yes": "Yes", "no": "Yes indeed"}, {"yes": "Yes, it is", "no": "Yes"}])
def test_check_labels_refuses_one_label_a_prefix_of_the_other(tokenizer, labels):
    assert _ids(tokenizer, "Yes indeed")[:1] == _ids(tokenizer, "Yes")             # the precondition: a token prefix
    with pytest.raises(ValueError, match="prefix"):
        check_labels(tokenizer, labels)


def test_check_labels_allows_a_shared_first_token(tokenizer):
    ids = check_labels(tokenizer, SHARED_FIRST)
    assert ids["yes"][0] == ids["no"][0] and ids["yes"] != ids["no"] and len(ids["yes"]) == len(ids["no"]) == 2


# ── boundary check ───────────────────────────────────────────────────────────

def test_check_boundary_passes_the_chat_template_end(tokenizer, question):
    for label in (*ONE_TOKEN.values(), *MULTI.values(), *SHARED_FIRST.values()):
        assert check_boundary(tokenizer, question, label) is None


@pytest.mark.parametrize("prompt, label", [("Answer: Ye", "s"), ("Answer: ", "Yes"), ("Answer: hello", "world")])
def test_check_boundary_refuses_a_merging_tokenizer(tokenizer, prompt, label):
    assert _ids(tokenizer, prompt + label) != _ids(tokenizer, prompt) + _ids(tokenizer, label)     # they do merge
    with pytest.raises(ValueError, match="boundary|merge"):
        check_boundary(tokenizer, prompt, label)


def test_label_logps_batch_refuses_a_merging_prompt_and_a_bad_label_pair(tiny_model, tokenizer, question):
    with pytest.raises(ValueError):
        label_logps_batch(tiny_model, tokenizer, [question, "Answer: "], ONE_TOKEN, batch_size=2, top_k=3)
    with pytest.raises(ValueError):
        label_logps_batch(tiny_model, tokenizer, [question], {"yes": "Yes", "no": "Yes"}, batch_size=2, top_k=3)


# ── the numbers ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("labels", [ONE_TOKEN, MULTI, SHARED_FIRST, MIXED], ids=["one", "multi", "shared", "mixed"])
def test_label_logps_equal_the_reference_forward(tiny_model, tokenizer, question, labels):
    (row,) = label_logps_batch(tiny_model, tokenizer, [question], labels, batch_size=4, top_k=5)
    assert set(row) == {"label_ids", "token_logps", "logp", "top_tokens", "prompt_sha256"}
    for name, text in labels.items():
        ref, _ = _reference(tiny_model, tokenizer, question, text)
        assert row["label_ids"][name] == _ids(tokenizer, text)
        assert len(row["token_logps"][name]) == len(row["label_ids"][name])
        assert row["token_logps"][name] == pytest.approx(ref, abs=1e-5)
        assert row["logp"][name] == pytest.approx(sum(ref), abs=1e-5)
        assert row["logp"][name] == pytest.approx(sum(row["token_logps"][name]), abs=1e-9)
        assert all(isinstance(x, float) for x in row["token_logps"][name]) and isinstance(row["logp"][name], float)


def test_the_fast_path_equals_the_full_sequence_path(tiny_model, tokenizer, prompts):
    """"Yes" alone is one token in both calls; with "No" it is read on the fast path (one forward of the prompt), with
    "No, it is not" on the full-sequence path. Both give the same log p of "Yes" and the same top tokens."""
    fast = label_logps_batch(tiny_model, tokenizer, prompts, ONE_TOKEN, batch_size=3, top_k=5)
    full = label_logps_batch(tiny_model, tokenizer, prompts, MIXED, batch_size=3, top_k=5)
    for f, g in zip(fast, full):
        assert f["label_ids"]["yes"] == g["label_ids"]["yes"] == [9454]
        assert f["logp"]["yes"] == pytest.approx(g["logp"]["yes"], abs=1e-5)
        assert f["token_logps"]["yes"] == pytest.approx(g["token_logps"]["yes"], abs=1e-5)
        assert [t[0] for t in f["top_tokens"]] == [t[0] for t in g["top_tokens"]]
        assert f["prompt_sha256"] == g["prompt_sha256"]


def test_one_token_mass_is_the_two_next_token_probabilities(tiny_model, tokenizer, question):
    (row,) = label_logps_batch(tiny_model, tokenizer, [question], ONE_TOKEN, batch_size=1, top_k=0)
    _, first = _reference(tiny_model, tokenizer, question, "Yes")
    mass = math.exp(row["logp"]["yes"]) + math.exp(row["logp"]["no"])
    assert mass == pytest.approx(float(first[9454] + first[2753]), rel=1e-4)


def test_a_shared_first_token_is_not_counted_twice(tiny_model, tokenizer, question):
    """Both labels start with "Yes": each label's log p is its whole sequence, so the probability of the two complete
    labels is at most the probability of that shared first token (summing first tokens would count it twice)."""
    (row,) = label_logps_batch(tiny_model, tokenizer, [question], SHARED_FIRST, batch_size=1, top_k=0)
    _, first = _reference(tiny_model, tokenizer, question, "Yes")
    p_first = float(first[9454])
    assert row["token_logps"]["yes"][0] == pytest.approx(row["token_logps"]["no"][0], abs=1e-6)
    assert row["token_logps"]["yes"][0] == pytest.approx(math.log(p_first), abs=1e-5)
    mass = math.exp(row["logp"]["yes"]) + math.exp(row["logp"]["no"])
    assert mass <= p_first * (1 + 1e-5) and mass < 2 * p_first


def test_top_tokens_are_the_first_answer_positions_distribution(tiny_model, tokenizer, prompts):
    for labels in (ONE_TOKEN, MULTI):
        rows = label_logps_batch(tiny_model, tokenizer, prompts, labels, batch_size=2, top_k=5)
        for prompt, row in zip(prompts, rows):
            _, first = _reference(tiny_model, tokenizer, prompt, "Yes")
            top = torch.topk(first, 5)
            assert [t[0] for t in row["top_tokens"]] == top.indices.tolist()
            assert [t[1] for t in row["top_tokens"]] == [tokenizer.decode([i]) for i in top.indices.tolist()]
            assert [t[2] for t in row["top_tokens"]] == pytest.approx(top.values.tolist(), rel=1e-4)
    assert all(r["top_tokens"] == [] for r in label_logps_batch(tiny_model, tokenizer, prompts, ONE_TOKEN, 3, top_k=0))


# ── identity of the prompt, batching ─────────────────────────────────────────

def test_prompt_sha256_is_the_hash_of_the_prompt_ids(tiny_model, tokenizer, prompts):
    rows = label_logps_batch(tiny_model, tokenizer, [*prompts, prompts[0]], MULTI, batch_size=2, top_k=0)
    for prompt, row in zip([*prompts, prompts[0]], rows):
        ids = token_ids(tokenizer, prompt)
        assert row["prompt_sha256"] == hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    assert rows[0]["prompt_sha256"] == rows[3]["prompt_sha256"] and len({r["prompt_sha256"] for r in rows}) == 3
    again = label_logps_batch(tiny_model, tokenizer, prompts, ONE_TOKEN, batch_size=1, top_k=0)
    assert [r["prompt_sha256"] for r in again] == [r["prompt_sha256"] for r in rows[:3]]       # not the labels'


@pytest.mark.parametrize("labels", [ONE_TOKEN, MULTI, SHARED_FIRST], ids=["one", "multi", "shared"])
def test_batching_does_not_change_the_numbers(tiny_model, tokenizer, prompts, labels):
    """Three prompts of different lengths (left-padded by different amounts in one batch): batch size 1 and 3 agree."""
    one = label_logps_batch(tiny_model, tokenizer, prompts, labels, batch_size=1, top_k=4)
    three = label_logps_batch(tiny_model, tokenizer, prompts, labels, batch_size=3, top_k=4)
    assert len(one) == len(three) == 3
    for a, b in zip(one, three):
        assert a["label_ids"] == b["label_ids"] and a["prompt_sha256"] == b["prompt_sha256"]
        for name in labels:
            assert a["token_logps"][name] == pytest.approx(b["token_logps"][name], abs=1e-5)
            assert a["logp"][name] == pytest.approx(b["logp"][name], abs=1e-5)
        assert [t[0] for t in a["top_tokens"]] == [t[0] for t in b["top_tokens"]]
        assert [t[2] for t in a["top_tokens"]] == pytest.approx([t[2] for t in b["top_tokens"]], rel=1e-4)


def test_no_prompt_gives_no_row(tiny_model, tokenizer):
    assert label_logps_batch(tiny_model, tokenizer, [], ONE_TOKEN, batch_size=2, top_k=3) == []


# ── chat templates ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("template", ["qwen3", "mistral_small_3_2"])
def test_two_chat_templates(tiny_model, tokenizer, monkeypatch, template):
    """Qwen3's own template (thinking off: the prompt ends after an empty think block) and Mistral Small 3.2's (the
    prompt ends at [/INST]), on the tiny model: the boundary holds and the numbers equal the reference."""
    if template != "qwen3":
        monkeypatch.setattr(tokenizer, "chat_template", MISTRAL_TEMPLATE.read_text(encoding="utf-8"))
    prompt = render_chat(tokenizer, [{"role": "user", "content": QUESTION}])
    assert prompt.endswith("<think>\n\n</think>\n\n" if template == "qwen3" else "[/INST]")
    for labels in (ONE_TOKEN, MULTI):
        for text in labels.values():
            check_boundary(tokenizer, prompt, text)
        (row,) = label_logps_batch(tiny_model, tokenizer, [prompt], labels, batch_size=1, top_k=3)
        for name, text in labels.items():
            ref, _ = _reference(tiny_model, tokenizer, prompt, text)
            assert row["logp"][name] == pytest.approx(sum(ref), abs=1e-5)


# ── broken logits ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("labels", [ONE_TOKEN, MULTI], ids=["fast", "full"])
def test_non_finite_logits_are_refused(tiny_model, tokenizer, question, value, labels):
    """A NaN or an infinity in the logits (broken weights, an overflow) is refused on both paths, never stored."""
    def broken(module, args, output):
        output = output.clone()
        output[..., 0] = value
        return output
    handle = tiny_model.lm_head.register_forward_hook(broken)
    try:
        with pytest.raises(NonFiniteProbabilityError, match="not finite"):
            label_logps_batch(tiny_model, tokenizer, [question], labels, batch_size=1, top_k=3)
    finally:
        handle.remove()
