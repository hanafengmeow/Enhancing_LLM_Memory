"""The names callers used before llm/ was split by job, re-exported unchanged (the stages and tests
import them from here; new code imports from loading.py, generation.py, scoring.py and states.py).

    load_model             -> loading.py
    generate_greedy        -> generation.py  (one prompt, the new text)
    letter_token_ids,
    letter_probs           -> scoring.py     (one prompt)
    continuation_logprobs  -> scoring.py     ((total, mean, n_tokens) per continuation, full passes)
    last_token_states      -> states.py      ([n_texts, n_layers, d] at the last token)
"""

from __future__ import annotations

from .generation import generate_greedy
from .loading import load_model
from .scoring import continuation_logprobs, letter_probs, letter_token_ids
from .states import last_token_states

__all__ = ["load_model", "generate_greedy", "letter_token_ids", "letter_probs", "continuation_logprobs",
           "last_token_states"]
