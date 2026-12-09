"""forward.py: an answer's forward score is the log p of each token the model wrote and of the end-of-turn token,
read from a teacher-forced pass over the prompt and the answer, whatever the batching; the ids are scored as given,
never re-tokenized."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import token_ids      # noqa: E402

from popqa.common.decoding import turn_end_id        # noqa: E402
from popqa.common.forward import forward_scores      # noqa: E402
from popqa.common.prompt import open_prompt          # noqa: E402


def test_forward_scores_are_teacher_forced_log_probabilities(tokenizer, tiny_model):
    prompts = [token_ids(tokenizer, open_prompt(tokenizer, q)) for q in ("What genre is Them?", "Who is the father of Zeus?")]
    answers = [token_ids(tokenizer, "Rock music"), []]                # an empty answer scores the end token alone
    items = [(f"x{i}", p, a) for i, (p, a) in enumerate(zip(prompts, answers))]
    got = forward_scores(tiny_model, tokenizer, items, batch_size=2)
    end = turn_end_id(tokenizer)
    for (_, p, a), g in zip(items, got):
        ids = p + a + [end]
        with torch.no_grad():
            logp = tiny_model(input_ids=torch.tensor([ids])).logits[0].float().log_softmax(-1)
        want = [float(logp[len(p) - 1 + j, t]) for j, t in enumerate(a + [end])]
        assert g["token_logps"] == pytest.approx(want, abs=1e-4) and len(g["token_logps"]) == len(a) + 1
        assert g["forward_sum"] == pytest.approx(sum(want), abs=1e-3)
        assert g["forward_mean"] == pytest.approx(sum(want) / (len(a) + 1), abs=1e-3) and g["score_tokens"] == len(ids)
    one_by_one = forward_scores(tiny_model, tokenizer, items, batch_size=1)
    assert [g["forward_sum"] for g in one_by_one] == pytest.approx([g["forward_sum"] for g in got], abs=1e-4)


def test_the_ids_are_scored_as_given(tokenizer, tiny_model):
    """Two id sequences that decode to the same text get their own scores: nothing is re-tokenized from text."""
    p = token_ids(tokenizer, open_prompt(tokenizer, "What genre is Them?"))
    whole = token_ids(tokenizer, "rock")
    split = [tokenizer.convert_tokens_to_ids("r"), tokenizer.convert_tokens_to_ids("ock")]
    assert tokenizer.decode(split) == tokenizer.decode(whole) and split != whole
    a, b = forward_scores(tiny_model, tokenizer, [("a", p, whole), ("b", p, split)], batch_size=2)
    assert len(a["token_logps"]) == len(whole) + 1 and len(b["token_logps"]) == 3 and a["forward_sum"] != b["forward_sum"]
