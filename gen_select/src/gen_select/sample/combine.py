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
would draw the same answers); papers in another order or a paper with another answer count than its run states. The
rows are written paper by paper through a temporary file, each checked against SAMPLE_COLUMNS, and the run completes
only with papers x answers rows (finish_run).
"""

from __future__ import annotations

from itertools import zip_longest
from pathlib import Path

from shared_core.common.config import ConfigError
from shared_core.common.files import compress_jsonl, jsonl_line, temp_file_for
from shared_core.common.runs import (STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.llm.loading import IDENTITY_KEYS

from ..common.answer_run import finish_run, readme_text
from ..common.experiment import load_experiment
from ..common.fetch import complete_run_here
from ..common.rows import check_row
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


def checked_sources(exp: dict) -> list[dict]:
    """Each run's settings, checked (module docstring)."""
    cards = [(ref, (read_run_card(complete_run_here(ref, STEP, SAMPLES_FILE)) or {}).get("settings") or {})
             for ref in exp["runs"]]
    first = cards[0][1]
    for ref, s in cards:
        if s.get("model") != exp["model"]:
            raise UpstreamError(f"{ref} was made with {s.get('model')!r}, this run names {exp['model']!r}")
        other = {k: (first.get(k), s.get(k)) for k in SAME if s.get(k) != first.get(k)}
        if other:
            raise UpstreamError(f"{ref} differs from {cards[0][0]} in {other}: not the same setting")
    seeds = [s.get("seed") for _, s in cards]
    if None in seeds or len(set(seeds)) < len(seeds):
        raise UpstreamError(f"the runs' base seeds {seeds} must be set and differ (the same seed repeats draws)")
    return [{"run": ref, "n_samples": int(s["n_samples"]), "seed": s["seed"]} for ref, s in cards]


def combine_samples(exp_name: str | Path, tag: str | None = None) -> Path:
    """The combined sample run of the experiment file ``exp_name``. Returns its folder."""
    exp = load_combine_experiment(exp_name)
    sources = checked_sources(exp)
    first = (read_run_card(complete_run_here(sources[0]["run"], STEP, SAMPLES_FILE)) or {})["settings"]
    offsets = [sum(s["n_samples"] for s in sources[:i]) for i in range(len(sources))]
    total = sum(s["n_samples"] for s in sources)
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {**{k: first.get(k) for k in SAME}, "n_samples": total,
                "combined_from": [{**s, "first_index": o} for s, o in zip(sources, offsets)]}
    if finished_with_settings(run_dir, settings):
        if (run_dir / SAMPLES_FILE).exists():
            compress_jsonl(run_dir / SAMPLES_FILE)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), inputs=[],
                   expected={STEP: first["n_papers"] * total}, compressed=True, upstream_runs=list(exp["runs"]))
    out, tmp = run_dir / SAMPLES_FILE, temp_file_for(run_dir / SAMPLES_FILE)
    with open(tmp, "w", encoding="utf-8") as f:
        for papers in zip_longest(*(iter_paper_samples(s["run"]) for s in sources)):
            if None in papers or len({pid for pid, _ in papers}) != 1:
                raise RunConfigError(f"the runs list other papers or another paper order near {papers[0] and papers[0][0]}")
            for (pid, rows), s, o in zip(papers, sources, offsets):
                if [r["sample_index"] for r in rows] != list(range(s["n_samples"])):
                    raise RunConfigError(f"{s['run']}: paper {pid} has sample indices other than 0..{s['n_samples'] - 1}")
                f.write("".join(jsonl_line(check_row({**r, "sample_index": r["sample_index"] + o}, SAMPLE_COLUMNS,
                                                     f"{SAMPLES_FILE} (combine)")) for r in rows))
    tmp.replace(out)
    what = ("answers of several runs of one setting, one after the other per paper: " + "; ".join(
        f"{s['run']} (base seed {s['seed']}) as sample indices {o}..{o + s['n_samples'] - 1}"
        for s, o in zip(sources, offsets)) + f"; temperature {first.get('temperature')}, top_p {first.get('top_p')}, "
        f"top_k {first.get('top_k')}; batch_index and batch_seed are the source run's")
    return finish_run(STEP, run_dir, SAMPLES_FILE, True,
                      lambda card: readme_text(card, what, SAMPLES_FILE, "(paper, sample index)", SAMPLE_COLUMNS))
