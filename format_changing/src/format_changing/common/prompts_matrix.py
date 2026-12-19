"""Track B 20-cell fair cross-task format matrix and unified prompt dispatcher.

Every cell receives only method-view fields: (paper_id, title, year) on Paper and
(text_id, question) on PopQA. Privileged metadata keys are strictly refused.
"""

from __future__ import annotations

import json

from shared_core.llm.chat import render_chat

from .examples import FEWSHOT, POPQA_FEWSHOT, paper_examples_for
from .prompts_minyan import (
    FORBIDDEN_ITEM_KEYS,
    MINYAN_STOP,
    OPEN_SYSTEM,
    TRACK_A_PAPER_CELLS,
    TRACK_A_POPQA_DIAG_CELLS,
    build_minyan_prompt,
    check_method_item,
    open_user_text,
)

FORMATS: tuple[str, ...] = ("nl", "kv", "json", "md_table", "wiki_infobox")
WRAPPERS: tuple[str, ...] = ("raw", "chat")
SHOTS: tuple[int, ...] = (0, 3)
TRACK_B_CELLS: tuple[str, ...] = tuple(f"{f}_{w}_{s}" for f in FORMATS for w in WRAPPERS for s in SHOTS)
PAPER_CELL_ALIASES: dict[str, str] = {"chat0": "nl_chat_0", "chat3": "nl_chat_3"}
TRACK_A_ONLY_PAPER_CELLS: tuple[str, ...] = tuple(c for c in TRACK_A_PAPER_CELLS if c not in PAPER_CELL_ALIASES)
PAPER_ALL_CELLS: tuple[str, ...] = TRACK_B_CELLS + TRACK_A_ONLY_PAPER_CELLS
POPQA_ALL_CELLS: tuple[str, ...] = TRACK_B_CELLS
STRUCTURED_FORMATS: tuple[str, ...] = ("kv", "json", "md_table", "wiki_infobox")

POPQA_NL_SYSTEM = (
    "You are a knowledgeable assistant. Answer factually and concisely. "
    "Return the answer only, with no additional text."
)
PAPER_STRUCT_USER_0 = (
    "Complete the record started in the assistant turn with a semicolon separated list "
    "of full author names only, with no additional text."
)
POPQA_STRUCT_USER_0 = (
    "Complete the record started in the assistant turn with the answer to the question only, "
    "with no additional text."
)

STOP_STRINGS: dict[str, tuple[str, ...]] = {
    "nl_raw": ("\n",),
    "nl_chat": (),
    "kv": ("\n",),
    "json": ('"\n}', '",\n', '"\n', '"}'),
    "md_table": (" |\n", "|\n", "\n"),
    "wiki_infobox": ("\n}}", "\n|", "\n"),
}


def popqa_nl_user(question: str) -> str:
    return f"{question} Return the answer only, with no additional text."


def single_line(s: str) -> str:
    return s.replace("\n", " ")


def json_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def md_cell(s: str) -> str:
    return s.replace("\n", " ").replace("|", "\\|")


def wiki_val(s: str) -> str:
    return s.replace("\n", " ").replace("}}", "} }")


def table_header(task: str) -> str:
    if task == "paper":
        return "| Title | Year | Authors |\n| --- | --- | --- |"
    if task == "popqa":
        return "| Question | Answer |\n| --- | --- |"
    raise ValueError(f"unknown Track B task {task!r}")


def _format_record(fmt: str, task: str, item: dict, answer: str | None = None) -> str:
    """Render a complete example (answer set) or incomplete target prefix (answer None)."""
    if task == "paper":
        title, year = item["title"], item["year"]
        if fmt == "kv":
            head = f"Title: {single_line(title)}\nYear: {year}\nAuthors:"
            return head if answer is None else f"{head} {single_line(answer)}"
        if fmt == "json":
            head = f'{{\n  "title": {json_str(title)},\n  "year": {year},\n  "authors": '
            return f'{head}"' if answer is None else f"{head}{json_str(answer)}\n}}"
        if fmt == "md_table":
            head = f"| {md_cell(title)} | {year} |"
            return head if answer is None else f"{head} {md_cell(answer)} |"
        head = f"{{{{Infobox paper\n| title = {wiki_val(title)}\n| year = {year}\n| authors ="
        return head if answer is None else f"{head} {wiki_val(answer)}\n}}}}"
    if task == "popqa":
        q = item["question"]
        if fmt == "kv":
            head = f"Question: {single_line(q)}\nAnswer:"
            return head if answer is None else f"{head} {single_line(answer)}"
        if fmt == "json":
            head = f'{{\n  "question": {json_str(q)},\n  "answer": '
            return f'{head}"' if answer is None else f"{head}{json_str(answer)}\n}}"
        if fmt == "md_table":
            head = f"| {md_cell(q)} |"
            return head if answer is None else f"{head} {md_cell(answer)} |"
        head = f"{{{{Infobox fact\n| question = {wiki_val(q)}\n| answer ="
        return head if answer is None else f"{head} {wiki_val(answer)}\n}}}}"
    raise ValueError(f"unknown Track B task {task!r}")


def shots_block(fmt: str, task: str, examples: tuple | None = None) -> str:
    """Format the 3-shot demonstration block for a structured Track B format."""
    if fmt not in STRUCTURED_FORMATS:
        raise ValueError(f"shots_block expects a structured format, got {fmt!r}")
    if task == "paper":
        ex_list = FEWSHOT if examples is None else examples
        rendered = [_format_record(fmt, task, e, "; ".join(e["authors"])) for e in ex_list]
    elif task == "popqa":
        ex_list = POPQA_FEWSHOT if examples is None else examples
        rendered = [_format_record(fmt, task, e, e["answer"]) for e in ex_list]
    else:
        raise ValueError(f"unknown Track B task {task!r}")
    if fmt == "md_table":
        return f"{table_header(task)}\n" + "\n".join(rendered)
    return "\n\n".join(rendered)


def target_prefix(fmt: str, task: str, item: dict) -> str:
    """Format the incomplete target record ending at the exact answer cursor."""
    check_method_item(item)
    if fmt not in STRUCTURED_FORMATS:
        raise ValueError(f"target_prefix expects a structured format, got {fmt!r}")
    return _format_record(fmt, task, item, answer=None)


def prefill_0(fmt: str, task: str, item: dict) -> str:
    """Format the 0-shot raw prompt and assistant-turn prefill for a structured format."""
    prefix = target_prefix(fmt, task, item)
    return f"{table_header(task)}\n{prefix}" if fmt == "md_table" else prefix


def _parse_track_b_cell(cell: str) -> tuple[str, str, int]:
    if cell not in TRACK_B_CELLS:
        raise ValueError(f"unknown Track B cell {cell!r}")
    body, shots_str = cell.rsplit("_", 1)
    fmt, wrapper = body.rsplit("_", 1)
    return fmt, wrapper, int(shots_str)


def _build_nl(task: str, wrapper: str, shots: int, item: dict, tokenizer, examples: tuple) -> tuple[str, tuple[str, ...]]:
    if wrapper == "chat":
        if task == "paper":
            prompt, _, _ = build_minyan_prompt("chat0" if shots == 0 else "chat3", item, tokenizer, task="paper")
            return prompt, STOP_STRINGS["nl_chat"]
        messages = [{"role": "system", "content": POPQA_NL_SYSTEM}]
        for e in examples:
            messages.append({"role": "user", "content": popqa_nl_user(e["question"])})
            messages.append({"role": "assistant", "content": e["answer"]})
        messages.append({"role": "user", "content": popqa_nl_user(item["question"])})
        return render_chat(tokenizer, messages, add_generation_prompt=True), STOP_STRINGS["nl_chat"]

    if task == "paper":
        blocks = [f"{open_user_text(single_line(e['title']), e['year'])}\nAnswer: {'; '.join(e['authors'])}" for e in examples]
        blocks.append(f"{open_user_text(single_line(item['title']), item['year'])}\nAnswer:")
    else:
        blocks = [f"{popqa_nl_user(single_line(e['question']))}\nAnswer: {single_line(e['answer'])}" for e in examples]
        blocks.append(f"{popqa_nl_user(single_line(item['question']))}\nAnswer:")
    return "\n\n".join(blocks), STOP_STRINGS["nl_raw"]


def _build_structured(
    task: str, fmt: str, wrapper: str, shots: int, item: dict, tokenizer, examples: tuple,
) -> tuple[str, tuple[str, ...]]:
    if wrapper == "raw":
        if shots == 0:
            return prefill_0(fmt, task, item), STOP_STRINGS[fmt]
        sep = "\n" if fmt == "md_table" else "\n\n"
        return f"{shots_block(fmt, task, examples)}{sep}{target_prefix(fmt, task, item)}", STOP_STRINGS[fmt]

    system = OPEN_SYSTEM if task == "paper" else POPQA_NL_SYSTEM
    user_0 = PAPER_STRUCT_USER_0 if task == "paper" else POPQA_STRUCT_USER_0
    user = user_0 if shots == 0 else f"{user_0}\n\nExamples:\n\n{shots_block(fmt, task, examples)}"
    head = render_chat(tokenizer, [{"role": "system", "content": system}, {"role": "user", "content": user}], add_generation_prompt=True)
    return head + prefill_0(fmt, task, item), STOP_STRINGS[fmt]


def build_cell_prompt(task: str, cell: str, item: dict, tokenizer) -> dict:
    """Unified prompt dispatcher across Track A, Track B, and PopQA diagnostic suites."""
    check_method_item(item)
    if task in ("popqa_diag_full", "popqa_diag_author"):
        if cell not in TRACK_A_POPQA_DIAG_CELLS:
            raise ValueError(f"cell {cell!r} is not allowed for diagnostic task {task!r}")
        prompt, wrapper, shot_set = build_minyan_prompt(cell, item, tokenizer, task=task)
        return {
            "prompt_text": prompt, "wrapper": wrapper, "format": cell,
            "shots": 0 if cell in ("chat0", "bib0") else 3,
            "stop_strings": MINYAN_STOP[cell], "shot_set": shot_set, "suite": "minyan_popqa_diag",
        }

    if task == "paper":
        canon = PAPER_CELL_ALIASES.get(cell, cell)
        if canon in TRACK_A_ONLY_PAPER_CELLS:
            prompt, wrapper, shot_set = build_minyan_prompt(canon, item, tokenizer, task="paper")
            return {
                "prompt_text": prompt, "wrapper": wrapper, "format": canon,
                "shots": 0 if canon == "bib0" else 3,
                "stop_strings": MINYAN_STOP[canon], "shot_set": shot_set, "suite": "track_a_paper",
            }
        if canon not in TRACK_B_CELLS:
            raise ValueError(f"unknown cell {cell!r} for task 'paper'")
        fmt, wrapper, shots = _parse_track_b_cell(canon)
        examples, shot_set = ((), "zero_shot") if shots == 0 else paper_examples_for(item["paper_id"])
        suite = "track_b_paper"
    elif task == "popqa":
        if cell not in POPQA_ALL_CELLS:
            raise ValueError(f"cell {cell!r} is not allowed for task 'popqa' Track B")
        fmt, wrapper, shots = _parse_track_b_cell(cell)
        examples, shot_set = ((), "zero_shot") if shots == 0 else (POPQA_FEWSHOT, "popqa_fewshot_3")
        suite = "track_b_popqa"
    else:
        raise ValueError(f"unknown task {task!r}")

    builder = _build_nl if fmt == "nl" else (lambda t, w, s, i, tok, ex: _build_structured(t, fmt, w, s, i, tok, ex))
    prompt, stops = builder(task, wrapper, shots, item, tokenizer, examples)
    return {
        "prompt_text": prompt, "wrapper": wrapper, "format": fmt,
        "shots": shots, "stop_strings": stops, "shot_set": shot_set, "suite": suite,
    }


__all__ = [
    "FORBIDDEN_ITEM_KEYS", "FORMATS", "PAPER_ALL_CELLS", "PAPER_CELL_ALIASES",
    "PAPER_STRUCT_USER_0", "POPQA_ALL_CELLS", "POPQA_NL_SYSTEM", "POPQA_STRUCT_USER_0",
    "SHOTS", "STOP_STRINGS", "TRACK_A_ONLY_PAPER_CELLS", "TRACK_B_CELLS", "WRAPPERS",
    "build_cell_prompt", "check_method_item", "json_str", "md_cell", "popqa_nl_user",
    "prefill_0", "shots_block", "single_line", "table_header", "target_prefix", "wiki_val",
]
