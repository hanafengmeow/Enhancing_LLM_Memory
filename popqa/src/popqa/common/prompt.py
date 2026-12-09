"""The open question of popqa (docs/designdoc.md, "The open question"): a prompt file of popqa/config/prompts/ named
by the experiment file (``prompt``), in the model's chat template with thinking as in core/config/models.yaml (off).
Every step that asks a question asks the experiment's one: the greedy reply, the forced starts, the samples and the
forward scores.

Two kinds of prompt file (the prompt test of 2026-12-09, user: the original authors' prompt, our ELM open question and
a combined one):

    plain     ``system`` and ``user`` (``{question}`` in it): open_question.json ("Answer briefly", the first smoke
              runs), open_question_elm.json (the ELM open question with "the answer" for the author list)
    few-shot  ``examples`` (relation, qid, question, answer), ``template`` ("Q: {question} A:"), ``join`` (a blank line),
              ``system`` and ``instruction`` (null or text): Mallen et al.'s prompt, open_question_mallen.json, and the
              combined one, open_question_combined.json. The user message is the instruction (if any), then one
              example per relation other than the question's own, each "Q: <question> A: <answer>", in an order of
              the question's text id (sha256 of text id and example qid: fixed, as Mallen shuffles per question), then
              "Q: <question> A:". A question whose relation is none of the examples' drops one example chosen by its
              text id, so every question sees as many examples as the others (Mallen: 15 of 16).

The question is put in by replacement, never str.format, so a question holding braces is sent as written."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from shared_core.llm.chat import render_chat

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"
DEFAULT = "open_question.json"          # the prompt of the first smoke runs; decoding.py finds the turn end with it
PLAIN_KEYS = {"system", "user"}
FEWSHOT_KEYS = {"system", "instruction", "template", "join", "examples"}
NOTE_KEYS = {"decoding"}                # notes for the reader, never sent (open_question.json, kept byte for byte: its sha256 is in the first smoke runs)


class PromptError(ValueError):
    """A prompt file that is neither kind, or a few-shot prompt asked without the text id it needs."""


def prompt_file(name: str) -> Path:
    f = PROMPTS_DIR / name
    if not (f.is_file() and name.startswith("open_question") and name.endswith(".json")):
        raise PromptError(f"no open-question prompt file {f}")
    return f


@lru_cache(maxsize=8)
def load_prompt(name: str) -> dict:
    """The prompt file ``name``, checked: plain (system, user with {question}) or few-shot (FEWSHOT_KEYS; template
    with {question}; examples with distinct relations and qids, each with a question and an answer)."""
    p = {k: v for k, v in json.loads(prompt_file(name).read_text(encoding="utf-8")).items()
         if not k.startswith("_") and k not in NOTE_KEYS}
    if set(p) == PLAIN_KEYS:
        if p["user"].count("{question}") != 1 or not p["system"].strip():
            raise PromptError(f"{name}: the user message must hold {{question}} once and the system message text")
    elif set(p) == FEWSHOT_KEYS:
        ex = p["examples"]
        if p["template"].count("{question}") != 1 or not ex or not p["join"]:
            raise PromptError(f"{name}: a template with {{question}} once, a join and examples are needed")
        if any(not (e.get("question", "").strip() and e.get("answer", "").strip() and e.get("relation") and e.get("qid"))
               for e in ex) or len({e["relation"] for e in ex}) != len(ex) or len({e["qid"] for e in ex}) != len(ex):
            raise PromptError(f"{name}: every example needs a relation, a qid, a question and an answer, each relation and qid once")
    else:
        raise PromptError(f"{name}: keys {sorted(p)} are neither {sorted(PLAIN_KEYS)} nor {sorted(FEWSHOT_KEYS)}")
    return p


def _key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def examples_for(p: dict, text_id: str, relation: str | None) -> list[dict]:
    """The examples a few-shot prompt shows one question (module docstring): all but its own relation's (or, when its
    relation is none of the examples', all but one chosen by its text id), in an order fixed by its text id."""
    ex = list(p["examples"])
    own = [e for e in ex if e["relation"] == relation]
    drop = own[0] if own else min(ex, key=lambda e: _key("drop", text_id, e["qid"]))
    kept = [e for e in ex if e is not drop]
    return sorted(kept, key=lambda e: _key("order", text_id, e["qid"]))


def open_messages(question: str, prompt: str = DEFAULT, text_id: str | None = None, relation: str | None = None) -> list[dict]:
    """The messages of one question (the text exactly as in the data file; the reader refuses an empty one,
    questions.load_questions). A few-shot prompt needs the question's ``text_id`` (its examples' order) and
    ``relation`` (whose example it leaves out)."""
    p = load_prompt(prompt)
    if "user" in p:
        return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].replace("{question}", question)}]
    if text_id is None:
        raise PromptError(f"{prompt} is a few-shot prompt: it needs the question's text id")
    shots = [p["template"].replace("{question}", e["question"]) + " " + e["answer"] for e in examples_for(p, text_id, relation)]
    body = p["join"].join([*shots, p["template"].replace("{question}", question)])
    user = (p["instruction"] + p["join"] + body) if p["instruction"] else body
    return ([{"role": "system", "content": p["system"]}] if p["system"] else []) + [{"role": "user", "content": user}]


def open_prompt(tokenizer, question: str, prompt: str = DEFAULT, text_id: str | None = None, relation: str | None = None) -> str:
    """The question in the model's chat template, ending where the answer begins."""
    return render_chat(tokenizer, open_messages(question, prompt, text_id, relation))


def text_prompt(tokenizer, text: dict, prompt: str) -> str:
    """The prompt of one distinct question text (``{"text_id", "question", "relation", ...}``, questions.texts)."""
    return open_prompt(tokenizer, text["question"], prompt, text["text_id"], text["relation"])


def prompt_sha256(name: str = DEFAULT) -> str:
    """The sha256 of the prompt file, recorded by every run that asks it."""
    return hashlib.sha256(prompt_file(name).read_bytes()).hexdigest()
