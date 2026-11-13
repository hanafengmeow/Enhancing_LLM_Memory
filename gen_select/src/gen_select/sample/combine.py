"""Several sample runs of one setting written as one sample run with more answers per paper, CPU only (the user,
2026-10-28: keep the queued 30-sample run, add 40 more answers per paper in a second run, read them as 70).

The runs, in the order the experiment file lists them, give each paper's answers one after the other: the first run's
sample indices 0..n1-1 stay, the second run's become n1..n1+n2-1, and so on; every other column is kept as written
(batch_index and batch_seed are the source run's). Example: a 30-answer run and a 40-answer run give 70 answers per
paper, indices 0..29 from the first and 30..69 from the second, so Step 2's first k answers are the first run's when
k <= 30.

Refused: fewer than two runs; a run not complete or not here (fetched from Hugging Face first when only its file is
missing, common/fetch.py); runs whose model, model identity, papers, prompt, temperature, top-p, top-k, token limit or
seed rule differ; two runs with the same base seed (their batches that start at the same paper and sample index
would draw the same answers); one shard of a sharded run; papers in another order. The
rows are written paper by paper through a temporary file, each checked against SAMPLE_COLUMNS, and the run completes
only with papers x answers rows (finish_run).
"""

from __future__ import annotations

from itertools import zip_longest
from pathlib import Path

from shared_core.common.answer_runs.rows import check_row
from shared_core.common.config import ConfigError
from shared_core.common.files import compress_jsonl, jsonl_line, stored_path, temp_file_for
from shared_core.common.runs import (STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref,
                                     write_run_card)
from shared_core.common.upstream import check_upstream
from shared_core.llm.loading import IDENTITY_KEYS

from ..common.answer_run import finish_run, readme_text
from ..common.experiment import load_experiment
from ..common.fetch import complete_run_here
from .results import SAMPLE_COLUMNS, SAMPLES_FILE, STEP, iter_paper_samples

KEYS = ("description", "step", "model", "tag", "runs")
SAME = ("model", "papers_file", "papers_sha256", "n_papers", "prompt_sha256", "temperature", "top_p", "top_k",
        "max_new_tokens", "seed_rule", *IDENTITY_KEYS)


def load_combine_experiment(name: str | Path) -> dict:
    """The settings of a combine experiment file; ``runs`` two or more distinct sample run references."""
    exp = load_experiment(name, STEP, KEYS, ())
    runs = exp["runs"]
    if not isinstance(runs, list) or len(runs) < 2 or len(set(runs)) < len(runs):
        raise ConfigError(f"{exp['file'].name}: runs must list two or more different sample runs, got {runs!r}")
    return exp


def checked_sources(exp: dict) -> tuple[list[dict], dict]:
    """Each run's entry (run, n_samples, seed, batch_size, first_index, its answers file) and the first run's
    settings, every run checked (module docstring): its file here (fetched when missing), not one shard of a sharded
    run (check_upstream), and of the same setting."""
    cards = []
    for ref in exp["runs"]:
        d = complete_run_here(ref, STEP, SAMPLES_FILE)
        check_upstream(ref, None)                               # refuses one shard of a sharded run
        cards.append((ref, d, read_run_card(d)["settings"]))
    first = cards[0][2]
    for ref, _, s in cards:
        if s.get("model") != exp["model"]:
            raise UpstreamError(f"{ref} was made with {s.get('model')!r}, this run names {exp['model']!r}")
        other = {k: (first.get(k), s.get(k)) for k in SAME if s.get(k) != first.get(k)}
        if other:
            raise UpstreamError(f"{ref} differs from {cards[0][0]} in {other}: not the same setting")
    seeds = [s.get("seed") for _, _, s in cards]
    if None in seeds or len(set(seeds)) < len(seeds):
        raise UpstreamError(f"the runs' base seeds {seeds} must be set and differ (the same seed repeats draws)")
    sources, offset = [], 0
    for ref, d, s in cards:
        sources.append({"run": ref, "n_samples": int(s["n_samples"]), "seed": s["seed"], "batch_size": s["batch_size"],
                        "first_index": offset, "file": stored_path(d / SAMPLES_FILE)})
        offset += int(s["n_samples"])
    return sources, first


def combine_samples(exp_name: str | Path, tag: str | None = None) -> Path:
    """The combined sample run of the experiment file ``exp_name``. Returns its folder."""
    exp = load_combine_experiment(exp_name)
    sources, first = checked_sources(exp)
    total = sum(s["n_samples"] for s in sources)
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    sizes = sorted({s["batch_size"] for s in sources})
    settings = {**{k: first.get(k) for k in SAME}, "n_samples": total, "batch_size": sizes[0] if len(sizes) == 1 else sizes,
                "combined_from": [{k: v for k, v in s.items() if k != "file"} for s in sources]}
    if finished_with_settings(run_dir, settings):
        if (run_dir / SAMPLES_FILE).exists():
            compress_jsonl(run_dir / SAMPLES_FILE)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(s["file"]) for s in sources],
                   expected={STEP: first["n_papers"] * total}, compressed=True, upstream_runs=list(exp["runs"]))
    out, tmp = run_dir / SAMPLES_FILE, temp_file_for(run_dir / SAMPLES_FILE)
    with open(tmp, "w", encoding="utf-8") as f:
        for papers in zip_longest(*(iter_paper_samples(s["run"]) for s in sources)):
            if None in papers or len({pid for pid, _ in papers}) != 1:
                raise RunConfigError(f"the runs list other papers or another paper order near {papers[0] and papers[0][0]}")
            for (_, rows), s in zip(papers, sources):
                f.write("".join(jsonl_line(check_row({**r, "sample_index": r["sample_index"] + s["first_index"]},
                                                     SAMPLE_COLUMNS, f"{SAMPLES_FILE} (combine)")) for r in rows))
    tmp.replace(out)
    what = ("answers of several runs of one setting, one after the other per paper: " + "; ".join(
        f"{s['run']} (base seed {s['seed']}, batch size {s['batch_size']}) as sample indices {s['first_index']}.."
        f"{s['first_index'] + s['n_samples'] - 1}" for s in sources) + f"; temperature {first.get('temperature')}, top_p {first.get('top_p')}, "
        f"top_k {first.get('top_k')}; batch_index and batch_seed are the source run's")
    return finish_run(STEP, run_dir, SAMPLES_FILE, True,
                      lambda card: readme_text(card, what, SAMPLES_FILE, "(paper, sample index)", SAMPLE_COLUMNS))
