"""The life of an answers run folder (the greedy and the sample steps): opened (papers, settings checked, run card,
model), finished (rows checked, README, complete, compressed last), its shards merged into one run (``merge_run``: the
folder, settings and papers of the merged run, then shared_core.common.answer_runs.shard_merge), and later read back
only when complete."""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.papers import load_papers
from shared_core.authorship.questions.open import PROMPT_FILE
from shared_core.common.answer_runs.batches import count_rows
from shared_core.common.answer_runs.shard_merge import check_shard_count, merge_shards
from shared_core.common.config import model_spec, path, prompt_path
from shared_core.common.files import compress_jsonl, sha256_file, stored_path, write_text_atomic
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, UpstreamError, check_settings, default_tag,
                                     experiment_entry, file_entry, finished_with_settings, new_run_dir, read_run_card,
                                     resolve_run, run_ref, write_run_card)
from shared_core.common.shards import SHARD_FIELD, shard_card, shard_tag, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

INPUTS = ("inputs",)                                          # under data/: the copied input files (data.md)


def base_settings(exp: dict, papers_file: Path, n_papers: int, limit: int | None) -> dict:
    """The settings every run of answers records (a step adds its own; the model identity is added once loaded)."""
    return {"model": exp["model"], "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
            "n_papers": n_papers, "limit": limit, "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE)),
            "batch_size": exp["batch_size"], "max_new_tokens": exp["max_new_tokens"]}


def run_papers(exp: dict, limit: int | None, shard: tuple[int, int] | None) -> tuple[Path, list[dict]]:
    """The papers file and the papers a run (or shard) answers: the first ``limit`` with --limit, then shard K of N's
    share (papers K, K+N, ...: shared_core.common.shards.take_shard; each paper's answers stay in one shard)."""
    papers_file = path("data").joinpath(*INPUTS, exp["papers"])
    papers = load_papers(papers_file)
    if limit is not None:
        default_tag(limit)                                     # refuses a limit below 1
        papers = papers[:limit]
    return papers_file, take_shard(papers, shard)


def run_tag(exp: dict, limit: int | None, tag: str | None) -> str:
    """The run's tag: --tag, else the experiment file's; ``<tag>-smoke<N>`` with --limit (a shard adds its suffix)."""
    return tag or (exp["tag"] if limit is None else f"{exp['tag']}-{default_tag(limit)}")


def open_run(step: str, exp: dict, limit, tag, accept_code_change, model, tokenizer, per_paper: int, out_name: str,
             compress: bool, step_settings: dict, shard: tuple[int, int] | None = None):
    """``(papers, run_dir, done, model, tokenizer)``: the papers (the first ``limit`` with --limit, tag
    ``<tag>-smoke<N>``; shard K of N: its share, folder ``<...>_<tag>.shard<K>of<N>/``), the run folder
    ``data/runs/<step>/<date>_<model>_<tag>/``, whether it is already complete
    with these settings (then nothing else is done; a plain ``out_name`` left by a stop before the compression is
    compressed, when ``compress``), and the model, loaded when none is given, with the run card written."""
    papers_file, papers = run_papers(exp, limit, shard)
    run_dir = new_run_dir(step, exp["model"], shard_tag(run_tag(exp, limit, tag), shard))
    settings = {**base_settings(exp, papers_file, len(papers), limit), **step_settings, SHARD_FIELD: shard_card(shard)}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if compress and (run_dir / out_name).exists():
            compress_jsonl(run_dir / out_name)
        print(f"[{step}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return papers, run_dir, True, model, tokenizer
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[file_entry(papers_file)],
                   expected={step: len(papers) * per_paper}, compressed=compress, upstream_runs=[],
                   **{SHARD_FIELD: shard_card(shard)})
    model, tokenizer = model_for_run(run_dir, exp["model"], settings, model, tokenizer)
    return papers, run_dir, False, model, tokenizer


def merge_run(step: str, exp: dict, n: int, limit: int | None, tag: str | None, per_paper: int, out_name: str,
              compress: bool, step_settings: dict, readme) -> Path:
    """The merged run ``<date>_<model>_<tag>/`` of the ``n`` shards of ``exp``'s run (``--merge-shards N``, CPU only):
    the whole paper list, the folder and the settings every shard recorded but its shard are worked out here as
    ``open_run`` does, and core's merge_shards checks the shards and writes the run. ``n`` is checked before the folder
    is made, so a refused count leaves no empty folder."""
    papers_file, papers = run_papers(exp, limit, None)
    check_shard_count(n)
    run_dir = new_run_dir(step, exp["model"], run_tag(exp, limit, tag))
    settings = {**base_settings(exp, papers_file, len(papers), limit), **step_settings}
    return merge_shards(step, run_dir, settings, papers, papers_file, exp["file"], n, per_paper, out_name, compress, readme)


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


def finish_run(step: str, run_dir: Path, out_name: str, compress: bool, readme) -> Path:
    """Rows written checked against the expectation, README, status complete; then, with ``compress``, the answers
    compressed last (the plain file stays until the run is complete)."""
    expected = (read_run_card(run_dir) or {})["expected"]
    written = {step: count_rows(run_dir / out_name)}
    if written != expected:
        raise RunConfigError(f"{run_ref(run_dir)}: rows written {written}, expected {expected}: the run is not complete")
    card = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    if compress:
        compress_jsonl(run_dir / out_name)
    print(f"[{step}] {run_ref(run_dir)} complete: {written}")
    return run_dir


def complete_run_dir(ref: str | Path, step: str, out_name: str) -> Path:
    """The folder of a complete run of ``step`` (``<step>/<run id>``) that holds its answers file ``out_name`` (plain or
    compressed); UpstreamError for a run of another step, a missing or incomplete run, or a missing answers file, so
    a later step never reads an empty upstream silently."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{step}/"):
        raise UpstreamError(f"{ref}: not a run of the {step} step (its runs are {step}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {step} run there (run.json status {card.get('status') if card else None!r})")
    if not stored_path(d / out_name).exists():                  # data files live on Hugging Face only (.gitignore)
        raise UpstreamError(f"{ref}: the complete run has no {out_name} here; fetch it from Hugging Face: "
                            f"python core/scripts/fetch.py --experiment gen_select --runs {run_ref(d)}")
    return d


def readme_text(card: dict, what: str, out_name: str, row: str, columns: dict) -> str:
    """A run's README.md: what it is, its settings, its answers file and every column, the accepted code changes."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        f"gen-select Step 1 (gen_select/docs/designdoc.md): {what}. Nothing is grouped or scored here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; rows expected {card.get('expected')}, "
        f"written {card.get('written')}",
        f"- max_new_tokens {s.get('max_new_tokens')}; batch_size {s.get('batch_size')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')}); prompt sha256 {s.get('prompt_sha256')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}",
        *([f"- merged from {len(card['shards'])} shards ({', '.join(card['shards'])}); batch_index and batch_seed are the "
           "shard's"] if card.get("shards") else []), "",
        "## Columns", "",
        f"`{out_name}`{' (.gz once complete)' if card.get('compressed') else ''}, one row per {row}:", "",
        "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in columns.items()), "",
        *code_changes_lines(card),
    ])
