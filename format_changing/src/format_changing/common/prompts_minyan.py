"""Verbatim Track A (Minyan) prompt builders and the list3_bibnames bridge arm.

All templates reproduce dd5993120-creator/cs7980@338f7ac80205be0940be55e0e39acb536cd7cfcc
character for character without escaping or adding BOS tokens (BOS is handled at the
token level in decoding.py).
"""

from __future__ import annotations

from shared_core.llm.chat import render_chat

from .examples import FEWSHOT, bibtex_name, paper_examples_for

FORBIDDEN_ITEM_KEYS: frozenset[str] = frozenset({
    "gold",
    "authors",
    "subj",
    "prop",
    "obj",
    "possible_answers",
    "s_aliases",
    "o_aliases",
    "s_uri",
    "o_uri",
    "s_wiki_title",
    "o_wiki_title",
    "s_pop",
    "o_pop",
    "field",
    "citation_bin",
    "group",
    "part",
    "block_id",
    "minyan_split",
})

OPEN_SYSTEM = (
    "You are a knowledgeable assistant. Answer factually and concisely. "
    "When asked for authors, return a semicolon separated list of full names only, "
    "with no additional text."
)

TRACK_A_PAPER_CELLS: tuple[str, ...] = (
    "chat0",
    "chat3",
    "list3",
    "list3_bibnames",
    "bib0",
    "bib3",
    "bib3chat",
)

TRACK_A_POPQA_DIAG_CELLS: tuple[str, ...] = (
    "chat0",
    "chat3",
    "list3",
    "bib0",
    "bib3",
    "bib3chat",
)

MINYAN_STOP: dict[str, tuple[str, ...]] = {
    "chat0": (),
    "chat3": (),
    "list3": ("\n",),
    "list3_bibnames": ("\n",),
    "bib0": ("},\n", "}\n"),
    "bib3": ("},\n", "}\n"),
    "bib3chat": ("},\n", "}\n"),
}

MINYAN_WRAPPER: dict[str, str] = {
    "chat0": "chat",
    "chat3": "chat",
    "list3": "raw",
    "list3_bibnames": "raw",
    "bib0": "raw",
    "bib3": "raw",
    "bib3chat": "chat",
}


def check_method_item(item: dict) -> None:
    """Refuse any privileged or gold metadata key inside a method-view item."""
    bad = FORBIDDEN_ITEM_KEYS.intersection(item)
    if bad:
        raise ValueError(f"forbidden keys in method item: {sorted(bad)}")


def open_user_text(title: str, year) -> str:
    return (
        f"Who are the authors of the paper titled '{title}' "
        f"which was published in {year}? "
        "Return a semicolon separated list of author names only."
    )


def listing_record(title: str, year, authors: list[str] | None = None) -> str:
    head = f"Title: {title}\nYear: {year}\nAuthors:"
    return head if authors is None else f"{head} {', '.join(authors)}"


def listing_prompt(title: str, year, examples: tuple = FEWSHOT) -> str:
    shots = "\n\n".join(listing_record(e["title"], e["year"], e["authors"]) for e in examples)
    return f"{shots}\n\n{listing_record(title, year)}"


def listing_bibnames_prompt(title: str, year, examples: tuple = FEWSHOT) -> str:
    shots = "\n\n".join(
        f"Title: {e['title']}\nYear: {e['year']}\nAuthors: {' and '.join(map(bibtex_name, e['authors']))}"
        for e in examples
    )
    return f"{shots}\n\n{listing_record(title, year)}"


def bibtex_prompt(title: str, year, key: str = "paper") -> str:
    return f"@article{{{key},\n  title = {{{title}}},\n  year = {{{year}}},\n  author = {{"


def bibtex_shots(examples: tuple = FEWSHOT) -> str:
    return "\n\n".join(
        bibtex_prompt(e["title"], e["year"], key=f"paper{i}")
        + " and ".join(map(bibtex_name, e["authors"]))
        + "},\n}"
        for i, e in enumerate(examples, 1)
    )


def bibtex_fewshot_prompt(title: str, year, examples: tuple = FEWSHOT) -> str:
    return bibtex_shots(examples) + "\n\n" + bibtex_prompt(title, year)


def bibtex_chat_prompt(tokenizer, title: str, year, examples: tuple = FEWSHOT) -> str:
    user = (
        f"Here are the BibTeX entries of three papers:\n\n{bibtex_shots(examples)}\n\n"
        f"Write the BibTeX entry of the paper titled '{title}', which was published in {year}, in the same form."
    )
    head = render_chat(tokenizer, [{"role": "user", "content": user}], add_generation_prompt=True)
    return head + bibtex_prompt(title, year)


def chat_fewshot_prompt(tokenizer, title: str, year, examples: tuple = FEWSHOT) -> str:
    messages = [{"role": "system", "content": OPEN_SYSTEM}]
    for e in examples:
        messages.append({"role": "user", "content": open_user_text(e["title"], e["year"])})
        messages.append({"role": "assistant", "content": "; ".join(e["authors"])})
    messages.append({"role": "user", "content": open_user_text(title, year)})
    return render_chat(tokenizer, messages, add_generation_prompt=True)


def _resolve_inputs(cell: str, item: dict, task: str) -> tuple[str, object, tuple, str]:
    if task == "paper":
        if cell not in TRACK_A_PAPER_CELLS:
            raise ValueError(f"cell {cell!r} is not allowed for task 'paper' Track A")
        title = item["title"]
        year = item["year"]
        if cell in ("chat0", "bib0"):
            return title, year, (), "zero_shot"
        examples, shot_set = paper_examples_for(item["paper_id"])
        return title, year, examples, shot_set
    if task == "popqa_diag_full":
        if cell not in TRACK_A_POPQA_DIAG_CELLS:
            raise ValueError(f"cell {cell!r} is not allowed for task 'popqa_diag_full'")
        shot_set = "zero_shot" if cell in ("chat0", "bib0") else "fewshot_main"
        return item["question"], "", (() if shot_set == "zero_shot" else FEWSHOT), shot_set
    if task == "popqa_diag_author":
        if cell not in TRACK_A_POPQA_DIAG_CELLS:
            raise ValueError(f"cell {cell!r} is not allowed for task 'popqa_diag_author'")
        shot_set = "zero_shot" if cell in ("chat0", "bib0") else "fewshot_main"
        return item["extracted_work"], "", (() if shot_set == "zero_shot" else FEWSHOT), shot_set
    raise ValueError(f"unknown Track A task {task!r}")


def build_minyan_prompt(cell: str, item: dict, tokenizer, *, task: str) -> tuple[str, str, str]:
    """Build a Track A prompt returning (prompt_text, wrapper, shot_set) without BOS prepending."""
    check_method_item(item)
    title, year, examples, shot_set = _resolve_inputs(cell, item, task)
    if cell == "chat0":
        messages = [
            {"role": "system", "content": OPEN_SYSTEM},
            {"role": "user", "content": open_user_text(title, year)},
        ]
        prompt = render_chat(tokenizer, messages, add_generation_prompt=True)
    elif cell == "chat3":
        prompt = chat_fewshot_prompt(tokenizer, title, year, examples=examples)
    elif cell == "list3":
        prompt = listing_prompt(title, year, examples=examples)
    elif cell == "list3_bibnames":
        prompt = listing_bibnames_prompt(title, year, examples=examples)
    elif cell == "bib0":
        prompt = bibtex_prompt(title, year)
    elif cell == "bib3":
        prompt = bibtex_fewshot_prompt(title, year, examples=examples)
    elif cell == "bib3chat":
        prompt = bibtex_chat_prompt(tokenizer, title, year, examples=examples)
    else:
        raise ValueError(f"unknown Track A cell {cell!r}")
    return prompt, MINYAN_WRAPPER[cell], shot_set
