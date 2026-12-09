"""The open question of popqa (docs/designdoc.md, "The open question"): popqa/config/prompts/open_question.json, a
system message and the question as given followed by " Answer briefly.", in the model's chat template with thinking
as in core/config/models.yaml (off). Every step that asks a question asks this one: the greedy reply, the forced
starts, the samples and the forward scores."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from shared_core.llm.chat import render_chat

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"
OPEN_FILE = PROMPTS_DIR / "open_question.json"


@lru_cache(maxsize=1)
def _open() -> dict:
    p = json.loads(OPEN_FILE.read_text(encoding="utf-8"))
    if "{question}" not in p["user"] or p["user"].count("{") != 1:
        raise ValueError(f"{OPEN_FILE}: the user message must hold {{question}} and no other field")
    return p


def open_messages(question: str) -> list[dict]:
    """The system and the user message of one question (the text exactly as in the data file)."""
    if not question.strip():
        raise ValueError("an empty question")
    p = _open()
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].replace("{question}", question)}]


def open_prompt(tokenizer, question: str) -> str:
    """The question in the model's chat template, ending where the answer begins."""
    return render_chat(tokenizer, open_messages(question))


def prompt_sha256() -> str:
    """The sha256 of the prompt file, recorded by every run that asks it."""
    return hashlib.sha256(OPEN_FILE.read_bytes()).hexdigest()
