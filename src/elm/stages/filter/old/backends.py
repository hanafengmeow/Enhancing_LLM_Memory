"""The two ways the old filter path asks a model: a local model (GPU) or a hosted one (OpenRouter).

Both answer one MC question (``mc``) or one open question (``open``) and say
what defines their run (``settings``); the runner (runner.py, next to this file) does the rest.
"""

from __future__ import annotations

from ....authorship.questions.mc4 import LETTERS4, mc_messages, parse_choice, probs_from_logprobs
from ....authorship.questions.open import open_messages
from ....common.config import load_config, model_spec
from ....llm.chat import render_chat, thinking_of
from ..results import cache_dir


class LocalBackend:
    """A model loaded in this process (GPU). Letter probabilities come from
    the logits of one forward pass; the open answer from greedy decoding."""

    name = "local"

    def __init__(self, model, tokenizer, hf_id: str | None = None,
                 max_new_tokens: int | None = None):
        from ....llm.generation import generate_greedy  # torch only needed here
        from ....llm.scoring import letter_probs
        self._letter_probs = letter_probs
        self._generate = generate_greedy
        self.model = model
        self.tokenizer = tokenizer
        self.hf_id = hf_id or getattr(model, "name_or_path", None) or model_spec()["hf_id"]
        self.max_new_tokens = max_new_tokens or int(load_config()["model"]["max_new_tokens"])

    @property
    def model_id(self) -> str:
        return self.hf_id

    def settings(self) -> dict:
        m = load_config()["model"]
        return {"backend": "local", "model": self.hf_id,
                "decoding": {"method": "greedy", "max_new_tokens": self.max_new_tokens,
                             "mc_answer": "argmax of the next-token probability of A/B/C/D",
                             "enable_thinking": thinking_of(self.hf_id),
                             "dtype": m.get("dtype")}}

    def mc(self, question_text: str) -> dict:
        text = render_chat(self.tokenizer, mc_messages(question_text))
        probs, chosen = self._letter_probs(self.model, self.tokenizer, text, LETTERS4)
        return {"probs": probs, "chosen": chosen, "answer_text": None}

    def open(self, title: str, year) -> str:
        text = render_chat(self.tokenizer, open_messages(title, year))
        return self._generate(self.model, self.tokenizer, text, self.max_new_tokens)


class OpenRouterBackend:
    """A hosted model through OpenRouter. The MC answer is parsed from the
    text (``parse_choice``); letter probabilities come from first-token
    logprobs when the provider returns them, else ``probs`` is None. Every
    response is cached in data/cache/filter/."""

    name = "openrouter"

    def __init__(self, model_slug: str, mc_max_tokens: int = 5,
                 open_max_tokens: int | None = None, timeout: float = 60):
        from ....llm import openrouter  # requests only needed here
        self._api = openrouter
        self.model = model_slug
        self.mc_max_tokens = mc_max_tokens
        self.open_max_tokens = open_max_tokens or int(load_config()["model"]["max_new_tokens"])
        self.timeout = timeout

    @property
    def model_id(self) -> str:
        return self.model

    def settings(self) -> dict:
        return {"backend": "openrouter", "model": self.model,
                "decoding": {"temperature": 0.0, "mc_max_tokens": self.mc_max_tokens,
                             "open_max_tokens": self.open_max_tokens, "reasoning_enabled": False,
                             "logprobs": True, "top_logprobs": 5}}

    def mc(self, question_text: str) -> dict:
        r = self._api.chat(self.model, mc_messages(question_text),
                           max_tokens=self.mc_max_tokens, timeout=self.timeout, cache_dir=cache_dir())
        return {
            "probs": probs_from_logprobs(r["letter_logprobs"]),
            "chosen": parse_choice(r["text"]),
            "answer_text": r["text"],
            "provider": r.get("provider"), "cache_key": r.get("cache_key"),
        }

    def open(self, title: str, year) -> dict:
        r = self._api.chat(self.model, open_messages(title, year),
                           max_tokens=self.open_max_tokens, timeout=self.timeout, cache_dir=cache_dir())
        return {"text": r["text"], "provider": r.get("provider"), "cache_key": r.get("cache_key")}


def check_model_ids(models: list[str]) -> None:
    """Print the OpenRouter ids that look like each requested model; stop on a typo (before any paid call)."""
    from ....llm import openrouter
    all_ids = set(openrouter.list_models())
    bad = []
    for m in models:
        family = m.split("/")[-1].split("-")[0]  # "qwen/qwen3-8b" -> "qwen3"
        similar = sorted(i for i in all_ids if family.lower() in i.lower())
        status = "OK" if m in all_ids else "NOT FOUND"
        print(f"{m}: {status}")
        if m not in all_ids:
            more = f" (+{len(similar) - 12} more)" if len(similar) > 12 else ""
            print("  similar ids on OpenRouter:", ", ".join(similar[:12]) + more or "(none)")
        if m not in all_ids:
            bad.append(m)
    if bad:
        raise SystemExit(f"unknown model id(s): {bad}. Pick one of the ids listed above.")
