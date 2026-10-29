"""readout.py: one generation gives the same letter readout as a separate forward pass
(shared_core.llm.scoring.letter_readout_batch) and the same answer as shared_core's greedy generation; NaN logits are
refused, never read as an answer."""

import pytest

pytest.importorskip("torch")

from gen_select.select.readout import read_and_answer  # noqa: E402
from gen_select.select.question import question_prompt  # noqa: E402
from shared_core.llm.generation import generate_batch  # noqa: E402
from shared_core.llm.scoring import NonFiniteProbabilityError, letter_readout_batch  # noqa: E402


def test_one_generation_reads_what_a_forward_pass_and_a_greedy_answer_read(tiny_model, tokenizer):
    prompts = [question_prompt(tokenizer, "A title", 1999, ["A. One", "B. Two; C. Three", "D. Four"]),
               question_prompt(tokenizer, "Another, longer title of a paper", 2011, ["E. Five", "F. Six"])]
    both = read_and_answer(tiny_model, tokenizer, prompts, "ABC", max_new_tokens=4, top_k=5)
    reads = letter_readout_batch(tiny_model, tokenizer, prompts, "ABC", batch_size=2, top_k=5)
    answers = generate_batch(tiny_model, tokenizer, prompts, max_new_tokens=4, batch_size=2)
    for (read, answer), ref, ref_answer in zip(both, reads, answers):
        assert read.probs == pytest.approx(ref.probs, rel=1e-5) and read.chosen == ref.chosen
        assert [t[0] for t in read.top_tokens] == [t[0] for t in ref.top_tokens]
        assert (answer.text, answer.finish_reason) == (ref_answer.text, ref_answer.finish_reason)


def test_nan_logits_are_refused(tiny_model, tokenizer, monkeypatch):
    real = tiny_model.generate

    def broken(*args, **kwargs):
        gen = real(*args, **kwargs)
        gen.logits[0][:] = float("nan")                  # broken logits at the answer position
        return gen

    monkeypatch.setattr(tiny_model, "generate", broken)
    with pytest.raises(NonFiniteProbabilityError):
        read_and_answer(tiny_model, tokenizer, [question_prompt(tokenizer, "T", 2000, ["A. One", "B. Two"])], "AB",
                        max_new_tokens=2, top_k=5)
