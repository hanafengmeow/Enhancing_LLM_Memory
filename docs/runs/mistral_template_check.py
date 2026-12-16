"""The check of core/config/chat_templates/mistral_small_3_2.jinja against Mistral's own encoding (2026-12-16; a record,
never imported). Mistral Small 3.2's repository has no chat template, only tekken.json; the template written for it must
give the token ids mistral_common gives for the same conversation, or the model would see another format than it was
trained on. For 203 real papers (every 45th row of core/data/inputs/step1_open_results.jsonl), the open question as
every model gets it (shared_core.authorship.questions.open.open_messages: our system message and the user message),
three conversations are compared id for id: (full) with Step 1's stored answer as the assistant turn, encoded by
mistral_common in its finetuning mode; (prompt) without the answer, add_generation_prompt=True, encoded by
mistral_common for serving (ends where the answer starts); (two_turn) the full one plus a second user turn. Added
2026-12-16 after code review: user-only questions, which get no system message (mistral_common adds none either):
(user_only_prompt, user_only_full) the open question's user message alone, as a prompt and with the answer; (names_prompt,
names_full) starts_choice's names question (starts_choice/config/prompts/mc_write_names_v2.txt, filled with the paper's
title and year and the names Step 1's answer wrote, joined by "; ", one user message as choose/names.py sends it), as a
prompt and with the answer. Ours:
AutoTokenizer.from_pretrained(<folder>, fix_mistral_regex=True), the template, the rendered text tokenized without
added special tokens.

Run from the repository root in a throwaway venv (never the project's .venv nor the cluster's env) holding
mistral_common, transformers 5.18.0, tokenizers 0.23.2, jinja2, pandas, pyyaml, nameparser and Unidecode, with a folder
holding the repository's tekken.json (huggingface_hub hf_hub_download of mistralai/Mistral-Small-3.2-24B-Instruct-2506):
    PYTHONPATH=core/src <venv>/bin/python docs/runs/mistral_template_check.py <folder>
Result (2026-12-16, mistral_common 1.13.1, tokenizer v11): papers 203 differing: full 0, prompt 0, two_turn 0; the
token after an answer is </s> (id 2), a special token. With fix_mistral_regex=False the ids were also identical on
these papers. Rerun with the user-only cases (2026-12-16): papers 203
differing: 0 in each of the seven forms; the token after an answer </s> (id 2), special.
"""
import json
import sys

from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from transformers import AutoTokenizer

from shared_core.authorship.papers import load_papers
from shared_core.authorship.questions.open import open_messages
from shared_core.common.config import CONFIG_DIR

folder = sys.argv[1]
papers = {p["paper_id"]: p for p in load_papers("core/data/inputs/papers_9108.csv")}
rows = [json.loads(line) for line in open("core/data/inputs/step1_open_results.jsonl", encoding="utf-8")][::45]
finetuning = MistralTokenizer.from_file(f"{folder}/tekken.json", mode=ValidationMode.finetuning)
serving = MistralTokenizer.from_file(f"{folder}/tekken.json", mode=ValidationMode.test)
tok = AutoTokenizer.from_pretrained(folder, fix_mistral_regex=True)
tok.chat_template = (CONFIG_DIR / "chat_templates" / "mistral_small_3_2.jinja").read_text(encoding="utf-8")
ROLES = {"system": SystemMessage, "user": UserMessage, "assistant": AssistantMessage}


def reference(messages, mode):
    return mode.encode_chat_completion(ChatCompletionRequest(messages=[ROLES[m["role"]](content=m["content"])
                                                                       for m in messages])).tokens


def ours(messages, generation_prompt):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt)
    return tok(text, add_special_tokens=False)["input_ids"]


NAMES_PROMPT = open("starts_choice/config/prompts/mc_write_names_v2.txt", encoding="utf-8").read()
differing = {"full": 0, "prompt": 0, "two_turn": 0, "user_only_prompt": 0, "user_only_full": 0, "names_prompt": 0,
             "names_full": 0}
ends = set()
for r in rows:
    p = papers[r["paper_id"]]
    messages = open_messages(p["title"], p["year"])
    full = messages + [{"role": "assistant", "content": r["generated_text"]}]
    two = full + [{"role": "user", "content": "Thank you."}]
    full_ids = ours(full, False)
    differing["full"] += full_ids != reference(full, finetuning)
    differing["prompt"] += ours(messages, True) != reference(messages, serving)
    differing["two_turn"] += ours(two, False) != reference(two, serving)
    ends.add(full_ids[-1])
    user = [messages[1]]
    answer = [{"role": "assistant", "content": r["generated_text"]}]
    differing["user_only_prompt"] += ours(user, True) != reference(user, serving)
    differing["user_only_full"] += ours(user + answer, False) != reference(user + answer, finetuning)
    names = [{"role": "user", "content": NAMES_PROMPT.format(title=p["title"], year=p["year"], names="; ".join(r["names"]))}]
    differing["names_prompt"] += ours(names, True) != reference(names, serving)
    differing["names_full"] += ours(names + answer, False) != reference(names + answer, finetuning)
special = {i for i, t in tok.added_tokens_decoder.items() if t.special}
print(f"papers {len(rows)} differing: {differing}; token after an answer {sorted(ends)} "
      f"({tok.convert_ids_to_tokens(sorted(ends)[0])}, special: {ends <= special})")
