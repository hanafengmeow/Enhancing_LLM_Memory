"""The life of a run of the GPU steps (greedy, answer, sample): the distinct question texts it answers (with --limit,
``limit`` of them taken in turn from every (source, relation) group; then shard K of N's share), its folder and settings, the
model, the rows written batch by batch and resumable (shared_core.common.answer_runs.batches), and its end (rows
checked against the expectation, README, status complete, the rows compressed last).

Every row is keyed by the text id of a distinct question text (questions.texts: the qid of its first question), never
by a qid, so a text asked once answers every question that has it. A shard holds texts K, K+N, ... of the run's list;
a later step reads every shard of a tag and checks that together they hold each text id once."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.batches import count_rows
from shared_core.common.config import ConfigError, model_spec, path
from shared_core.common.files import compress_jsonl, write_text_atomic
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag,
                                     experiment_entry, file_entry, finished_with_settings, new_run_dir, read_run_card,
                                     run_ref, write_run_card)
from shared_core.common.shards import SHARD_FIELD, shard_card, shard_tag, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

from .experiment import override_fields
from .prompt import prompt_sha256
from .questions import FILES, MANIFEST, POPQA, load_questions, method_view, texts

INPUTS = ("inputs",)                                          # under data/: the copied input files (data.md)
ALL_SOURCES = "all"                     # the four files, 18,647 texts: every run before 2026-12-17 (no scope recorded)
SCOPES = (ALL_SOURCES, POPQA)           # popqa: PopQA's own test.tsv only, 13,068 texts (design 2.4 and 4; the reviewer,
                                        # 2026-12-17: the new models answer PopQA only, LongTailQA is the user's call)
SCOPE = "scope"


def check_scope(scope: str) -> str:
    if scope not in SCOPES:
        raise ConfigError(f"scope is one of {SCOPES}, not {scope!r}")
    return scope


def run_scope(model_key: str | None, scope: str | None) -> str | None:
    """The scope a GPU run is asked over: --scope, checked; None (no --scope) keeps the old default, the four files,
    and records nothing. A model named with --model must name its scope, so a new model never runs the four files by
    default."""
    if scope is not None:
        return check_scope(scope)
    if model_key is not None:
        raise ConfigError(f"--model {model_key} needs --scope ({' or '.join(SCOPES)}): no default set of texts for a new model")
    return None


def scope_of(card: dict) -> str:
    """The texts a run covers: a GPU run's ``settings.scope``, a judge, merge or evaluate run's card field ``scope``;
    neither (every run before 2026-12-17, and any run over the four files): ALL_SOURCES."""
    return (card.get("settings") or {}).get(SCOPE, card.get(SCOPE, ALL_SOURCES))


def scope_field(scope: str) -> dict:
    """The card field a judge, merge or evaluate run writes: ``{"scope": scope}``, nothing for the four files (the
    cards written before stay as they are)."""
    return {} if scope == ALL_SOURCES else {SCOPE: scope}


def inputs_dir() -> Path:
    return path("data").joinpath(*INPUTS)


def smoke_texts(all_texts: list[dict], group_of: dict[str, tuple[str, str]], limit: int) -> list[dict]:
    """``limit`` texts taken in turn from every (source, relation) group of their first question (the first text of
    each group, then the second of each, ...; groups in the order they first appear), returned in the list's order, so
    a smoke run holds every kind of question (the first texts in file order would all be PopQA occupation questions).
    ``group_of``: {text id: (source, relation)}. No randomness: the same limit always gives the same texts."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, t in enumerate(all_texts):
        groups.setdefault(group_of[t["text_id"]], []).append(i)
    chosen, depth = [], 0
    while len(chosen) < min(limit, len(all_texts)):
        for members in groups.values():
            if depth < len(members) and len(chosen) < limit:
                chosen.append(members[depth])
        depth += 1
    return [all_texts[i] for i in sorted(chosen)]


def run_texts(limit: int | None, shard: tuple[int, int] | None, scope: str = ALL_SOURCES) -> list[dict]:
    """The distinct question texts a run (or shard) answers, each ``{"text_id", "question", "relation", "qids"}``: the
    questions of ``scope`` (ALL_SOURCES: the four files, 18,647 texts; POPQA: PopQA's own file, 13,068) filtered first,
    then made distinct, then ``limit`` of them taken in turn from every (source, relation) group (``smoke_texts``),
    then shard K of N's share. The texts are built from the method view: no answer reaches a GPU step (the relation
    only chooses a smoke run's texts)."""
    questions = scope_questions(load_questions(inputs_dir()), scope)
    all_texts = texts([method_view(q) for q in questions])
    if limit is not None:
        default_tag(limit)                                     # refuses a limit below 1
        by_qid = {q["qid"]: (q["source"], q["relation"]) for q in questions}
        all_texts = smoke_texts(all_texts, {t["text_id"]: by_qid[t["text_id"]] for t in all_texts}, limit)
    return take_shard(all_texts, shard)


def scope_questions(questions: list[dict], scope: str) -> list[dict]:
    """The questions of ``scope``, in file order."""
    return questions if check_scope(scope) == ALL_SOURCES else [q for q in questions if q["source"] == scope]


def run_tag(exp: dict, limit: int | None, tag: str | None) -> str:
    """The run's tag: --tag, else the experiment file's; ``<tag>-smoke<N>`` with --limit (a shard adds its suffix)."""
    base = tag or exp["tag"]
    return base if limit is None else f"{base}-{default_tag(limit)}"


def base_settings(exp: dict, n_texts: int, limit: int | None, shard: tuple[int, int] | None) -> dict:
    """The settings every GPU run of popqa records (a step adds its own; the model identity once it is loaded)."""
    inputs = inputs_dir()
    return {"model": exp["model"], "inputs": sorted(FILES.values()),
            "inputs_manifest": (inputs / MANIFEST).read_text(encoding="utf-8"), "n_texts": n_texts, "limit": limit,
            "prompt_file": exp["prompt"], "prompt_sha256": prompt_sha256(exp["prompt"]), "batch_size": exp["batch_size"],
            "max_new_tokens": exp["max_new_tokens"], SHARD_FIELD: shard_card(shard)}


def open_run(step: str, exp: dict, limit, tag, accept_code_change, model, tokenizer, per_text: int, out_name: str,
             step_settings: dict, shard: tuple[int, int] | None = None, scope: str | None = None):
    """``(texts, run_dir, done, model, tokenizer)``: the texts (``run_texts``), the folder
    ``data/runs/<step>/<date>_<model>_<tag>[.shard<K>of<N>]/``, whether it is already complete with these settings
    (then nothing else is done; a plain ``out_name`` left by a stop before the compression is compressed), and the
    model, loaded when none is given, with the run card written. ``scope``: run_scope's (None: the four files,
    not recorded, as every run before 2026-12-17)."""
    run_texts_ = run_texts(limit, shard, ALL_SOURCES if scope is None else scope)
    if not run_texts_:
        raise RunConfigError("no question texts for this run")
    run_dir = new_run_dir(step, exp["model"], shard_tag(run_tag(exp, limit, tag), shard))
    settings = {**base_settings(exp, len(run_texts_), limit, shard), **({} if scope is None else {SCOPE: scope}),
                **step_settings}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if (run_dir / out_name).exists():
            compress_jsonl(run_dir / out_name)
        print(f"[{step}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_texts_, run_dir, True, model, tokenizer
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]),
                   inputs=[file_entry(inputs_dir() / f) for f in (*sorted(FILES.values()), MANIFEST)],
                   expected={step: len(run_texts_) * per_text}, compressed=True, upstream_runs=[], **override_fields(exp))
    model, tokenizer = model_for_run(run_dir, exp["model"], settings, model, tokenizer)
    return run_texts_, run_dir, False, model, tokenizer


def model_for_run(run_dir: Path, model_key: str, settings: dict, model=None, tokenizer=None):
    """The model of a GPU run (loaded from models.yaml's ``model_key`` when none is given), refused when the run was
    begun with another model or chat template; its identity is added to the run card's settings."""
    if model is None:
        model, tokenizer = load_model(model_spec(model_key)["hf_id"])
    identity = model_identity(model, tokenizer)
    stored = (read_run_card(run_dir) or {}).get("settings") or {}
    changed = {k: (stored[k], v) for k, v in identity.items() if k in stored and stored[k] != v}
    if changed:
        raise RunConfigError(f"{run_ref(run_dir)} was written with another model or chat template: {changed}; use a new --tag")
    write_run_card(run_dir, settings={**settings, **identity})
    return model, tokenizer


def finish_run(step: str, run_dir: Path, out_name: str, readme) -> Path:
    """Rows written checked against the expectation, README, status complete; then the rows compressed last (the plain
    file stays until the run is complete)."""
    expected = (read_run_card(run_dir) or {})["expected"]
    written = {step: count_rows(run_dir / out_name)}
    if written != expected:
        raise RunConfigError(f"{run_ref(run_dir)}: rows written {written}, expected {expected}: the run is not complete")
    card = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / out_name)
    print(f"[{step}] {run_ref(run_dir)} complete: {written}")
    return run_dir


def complete_cpu_run(step: str, run_dir: Path, out_name: str, readme, written: int, **fields) -> dict:
    """The end of a CPU step's run (judge, merge, evaluate): ``written`` rows and ``fields`` into run.json, the README,
    status complete, then the rows file compressed last. Returns the card."""
    card = write_run_card(run_dir, written={step: written}, **fields)
    write_text_atomic(run_dir / "README.md", readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / out_name)
    return card


def readme_text(card: dict, what: str, out_name: str, row: str, columns: dict) -> str:
    """A run's README.md: what it is, its settings, its rows file and every column, the accepted code changes."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        f"popqa (popqa/docs/designdoc.md): {what}. Nothing is judged or scored here.", "",
        f"- status: {card.get('status')}; distinct question texts: {s.get('n_texts')} (limit {s.get('limit')}, shard "
        f"{s.get(SHARD_FIELD)}); rows expected {card.get('expected')}, written {card.get('written')}",
        f"- max_new_tokens {s.get('max_new_tokens')}; batch_size {s.get('batch_size')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')}); prompt {s.get('prompt_file')} sha256 "
        f"{s.get('prompt_sha256')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "",
        f"`{out_name}` (.gz once complete), one row per {row}:", "",
        "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in columns.items()), "",
        *code_changes_lines(card),
    ])
