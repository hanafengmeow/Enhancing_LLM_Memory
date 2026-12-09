"""Everything in the answer step that depends on which model runs and is not a decoding rule (the user, 2026-12-07:
pull it out on its own, so any model can be run at any time): whether a model's stored inputs are its own. The decoding rules (the stop
tokens, plain greedy decoding, the control tokens) are shared with the choose step in common/decoding.py. A model is
added with one entry in core/config/models.yaml and one experiment file, with no code change.

    asks_stored_question      whether the input rows' stored question is this model's (pipeline.run_answer)
    has_stored_samples        whether the ordinary pool (the stored samples) is this model's (pipeline.load_experiment)
    has_stored_greedy         whether the input rows' stored greedy answer is this model's (the evaluate step's baseline,
                              through results.py)
"""

from __future__ import annotations

INPUTS_MODEL = "qwen3-32b"               # whose answers the input rows hold: the question, the greedy answer, the stored samples (manifest.csv)


def asks_stored_question(model: str) -> bool:
    """True for the model whose answers the input rows hold: its stored question must be the question asked here. Any
    other model is asked in its own chat template from a paper's title and year, and nothing stored is used."""
    return model == INPUTS_MODEL


def has_stored_samples(model: str) -> bool:
    """True for the model whose samples the input rows store (the ordinary pool IS those samples)."""
    return model == INPUTS_MODEL


def has_stored_greedy(model: str) -> bool:
    """True for the model whose greedy answer the input rows store (``greedy_text``, ``greedy_finish``: Step 1's). Any
    other model's greedy answer is candidate 0 of its starts answer runs (results.load_greedy)."""
    return model == INPUTS_MODEL
