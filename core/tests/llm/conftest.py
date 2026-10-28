"""Fixtures of the llm tests: one MC prompt in the chat template, three prompts of different lengths,
one steering vector. The model is the tiny random Qwen3 of tests/conftest.py (CPU)."""

import pytest


@pytest.fixture(scope="module")
def prompt(tokenizer):
    from shared_core.authorship.questions.mc4 import mc4_text, mc_messages
    from shared_core.llm.chat import render_chat
    q = mc4_text("A Study of Something", 2015, [["A. One"], ["B. Two"], ["C. Three"], ["D. Four"]])
    return render_chat(tokenizer, mc_messages(q))


@pytest.fixture(scope="module")
def prompts(tokenizer):
    """Three prompts of different lengths (a system and a user turn, in the chat template), so a batch
    of them is left-padded by different amounts."""
    from shared_core.llm.chat import render_chat

    def make(user):
        return render_chat(tokenizer, [{"role": "system", "content": "Answer briefly."},
                                       {"role": "user", "content": user}])
    return [make("Who wrote 'A Study of Something' (2015)?"),
            make("Who wrote 'X'?"),
            make("Who are the authors of the paper titled 'A Much Longer Title With Many Words In It' "
                 "which was published in 2020? Return a semicolon separated list of author names only.")]


@pytest.fixture(scope="module")
def vector(tiny_model):
    import torch
    return torch.randn(tiny_model.config.hidden_size, generator=torch.Generator().manual_seed(1))
