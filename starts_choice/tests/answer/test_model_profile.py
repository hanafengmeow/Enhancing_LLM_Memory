"""model_profile.py: the answer step's rule that depends on the model and is not a decoding rule (those are tested in
tests/common/test_decoding.py)."""

from starts_choice.answer.model_profile import INPUTS_MODEL, asks_stored_question, has_stored_samples


def test_only_the_inputs_model_checks_the_stored_question_and_has_stored_samples():
    assert INPUTS_MODEL == "qwen3-32b"
    assert asks_stored_question("qwen3-32b") and has_stored_samples("qwen3-32b")
    for other in ("qwen2.5-72b", "gemma-4-31b"):
        assert not asks_stored_question(other) and not has_stored_samples(other)
