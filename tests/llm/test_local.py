"""llm/local.py: the pre-split names are the very functions of the new files (the stages and the older
tests import them from here, and tests monkeypatch ``elm.llm.local.load_model``)."""

import pytest

pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm import generation, loading, local, scoring, states  # noqa: E402


def test_reexports_are_the_same_objects():
    assert local.load_model is loading.load_model
    assert local.generate_greedy is generation.generate_greedy
    assert local.letter_token_ids is scoring.letter_token_ids
    assert local.letter_probs is scoring.letter_probs
    assert local.continuation_logprobs is scoring.continuation_logprobs
    assert local.last_token_states is states.last_token_states
    assert set(local.__all__) == {"load_model", "generate_greedy", "letter_token_ids", "letter_probs",
                                  "continuation_logprobs", "last_token_states"}
