"""Fixtures of the llm tests: one MC prompt in the chat template, one steering vector."""

import pytest


@pytest.fixture(scope="module")
def prompt(tokenizer):
    from elm.authorship.questions.mc4 import mc4_text, mc_messages
    from elm.llm.chat import render_chat
    q = mc4_text("A Study of Something", 2015, [["A. One"], ["B. Two"], ["C. Three"], ["D. Four"]])
    return render_chat(tokenizer, mc_messages(q))


@pytest.fixture(scope="module")
def vector(tiny_model):
    import torch
    return torch.randn(tiny_model.config.hidden_size, generator=torch.Generator().manual_seed(1))
