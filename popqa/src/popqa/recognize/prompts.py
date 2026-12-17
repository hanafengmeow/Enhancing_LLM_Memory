"""The recognize prompts (design 5 and 6.1): a versioned prompt file of popqa/config/prompts/ named by the experiment
file, one user message in the model's chat template (thinking as in core/config/models.yaml). The fields are put in
by one pass of replacement (never str.format), so braces in a question or a candidate are sent as written and a
candidate holding "{question}" is not filled in.

    binary        {question}, {candidate}: one candidate judged alone; the model writes Yes or No
    comparative   {question}, {candidates}: a window's candidates, one per line, unnumbered, in window order; the model
                  copies one of them or writes the reserved reply
"""

from __future__ import annotations

import re
from pathlib import Path

from shared_core.common.files import sha256_file
from shared_core.llm.chat import render_chat

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"
FIELDS = {"binary": ("{question}", "{candidate}"), "comparative": ("{question}", "{candidates}")}
SHOWN_JOIN = "\n"                 # a window's candidates, one per line (merge collapses white space inside an option)


def _path(name: str) -> Path:
    f = PROMPTS_DIR / name
    if not (name.startswith("recognize_") and name.endswith(".txt") and f.is_file()):
        raise ValueError(f"no recognize prompt file {f}")
    return f


def load_template(name: str, method: str) -> str:
    """The prompt file's text; refused unless each of the method's fields appears exactly once."""
    if method not in FIELDS:
        raise ValueError(f"unknown method {method!r}: one of {tuple(FIELDS)}")
    t = _path(name).read_text(encoding="utf-8")
    bad = [f for f in FIELDS[method] if t.count(f) != 1]
    if bad:
        raise ValueError(f"{name}: {bad} must each appear exactly once")
    return t


def template_sha256(name: str) -> str:
    return sha256_file(_path(name))


def _fill(template: str, values: dict[str, str]) -> str:
    return re.sub("|".join(re.escape(k) for k in values), lambda m: values[m.group(0)], template)


def _render(tokenizer, content: str) -> str:
    return render_chat(tokenizer, [{"role": "user", "content": content}])


def binary_prompt(tokenizer, template: str, question: str, candidate: str) -> str:
    return _render(tokenizer, _fill(template, {"{question}": question, "{candidate}": candidate}))


def window_prompt(tokenizer, template: str, question: str, shown: list[str]) -> str:
    return _render(tokenizer, _fill(template, {"{question}": question, "{candidates}": SHOWN_JOIN.join(shown)}))
