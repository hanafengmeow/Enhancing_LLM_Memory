"""Step 2 of gen-select (gen_select/docs/designdoc.md), CPU only: for every paper of a complete sample run, its first k
answers grouped into people and distinct lists (grouping.py) and the lists ranked by each rule the experiment file
names (rankings/) and its people by each people's rule it names (people_rankings/). Changing k or a rule needs only
this step again, no GPU.

``run_group`` reads the experiment file (every key required), brings the sample run's answers here when they live on
Hugging Face only (common/fetch.py: the user, 2026-10-28, every step), checks the sample run (complete, the same model, at
least k answers per paper, and log p in its first answer when a rule that reads it is named), streams its answers
paper by paper, writes groups.jsonl through a temporary file and a rename, each line checked against results.FIELDS
(shared_core.common.answer_runs.rows), completes the run (papers written equal to the sample run's papers) and compresses the file last
(groups.jsonl.gz; iter_groups reads either).
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.people import PEOPLE_RULE
from shared_core.common.answer_runs.rows import check_row
from shared_core.common.config import ConfigError
from shared_core.common.files import compress_jsonl, jsonl_line, stored_path, temp_file_for, write_text_atomic
from shared_core.common.runs import (COMPLETE, RunConfigError, STARTED, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.common.upstream import check_upstream

from ..common.experiment import load_experiment
from ..common.fetch import complete_run_here
from ..sample.results import SAMPLES_FILE, STEP as SAMPLE_STEP, iter_paper_samples, iter_samples
from .grouping import LIST_RULE, TIE_RULE, group_paper
from .people_rankings import PEOPLE_RANKINGS, total_probability as people_total_probability
from .rankings import RANKINGS, probability, total_probability
from .results import FIELDS, GROUPS_FILE, NESTED, RANKED_LISTS, RANKED_PEOPLE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "sample_run", "k", RANKED_LISTS, RANKED_PEOPLE)
NEED_LOGP = {RANKED_LISTS: (probability.NAME, total_probability.NAME), RANKED_PEOPLE: (people_total_probability.NAME,)}


def load_group_experiment(name: str | Path) -> dict:
    """The settings of a group experiment file; ``rankings`` a non-empty list of rules of rankings.RANKINGS,
    ``people_rankings`` a list (it may be empty: no step takes the top people) of rules of PEOPLE_RANKINGS."""
    exp = load_experiment(name, STEP, KEYS, ("k",))
    for key, known, may_be_empty in ((RANKED_LISTS, RANKINGS, False), (RANKED_PEOPLE, PEOPLE_RANKINGS, True)):
        rules = exp[key]
        if (not isinstance(rules, list) or (not rules and not may_be_empty) or any(r not in known for r in rules)
                or len(set(rules)) < len(rules)):
            raise ConfigError(f"{exp['file'].name}: {key} must list rules of {sorted(known)} once each, got {rules!r}")
    return exp


def group_line(paper_id: str, rows: list[dict], k: int, rules: list[str], people_rules: list[str]) -> dict:
    """One line of groups.jsonl: the paper's groups, the order of its lists under each rule and of its people under
    each people's rule."""
    g = group_paper(rows, k)
    ranks = {rule: [lst["list_id"] for lst in sorted(g["lists"], key=RANKINGS[rule])] for rule in rules}
    people_ranks = {rule: [p["person"] for p in sorted(g["people"], key=PEOPLE_RANKINGS[rule])] for rule in people_rules}
    return {"paper_id": paper_id, **g, "ranks": ranks, "people_ranks": people_ranks}


def run_group(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None) -> Path:
    """Step 2 for the experiment file ``exp_name``. Returns the run folder."""
    exp = load_group_experiment(exp_name)
    upstream = check_upstream(exp["sample_run"], None)
    complete_run_here(exp["sample_run"], SAMPLE_STEP, SAMPLES_FILE)  # its answers here (fetched if not), before any folder
    up = (read_run_card(upstream) or {}).get("settings") or {}
    if up.get("model") != exp["model"]:
        raise UpstreamError(f"{exp['sample_run']} was made with {up.get('model')!r}, this run names {exp['model']!r}")
    if int(up.get("n_samples", 0)) < exp["k"]:
        raise UpstreamError(f"{exp['sample_run']} has {up.get('n_samples')} answers per paper, k is {exp['k']}")
    need_logp = [r for key, rules in NEED_LOGP.items() for r in exp[key] if r in rules]
    if need_logp and next(iter_samples(exp["sample_run"]), {}).get("token_logp") is None:
        raise UpstreamError(f"{exp['sample_run']} has no log p (token_logp null): the rules {need_logp} cannot rank it")
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {"model": exp["model"], "sample_run": exp["sample_run"], "k": exp["k"],
                RANKED_LISTS: exp[RANKED_LISTS], RANKED_PEOPLE: exp[RANKED_PEOPLE], "people_rule": PEOPLE_RULE, "list_rule": LIST_RULE, "tie_rule": TIE_RULE}
    if finished_with_settings(run_dir, settings):
        if (run_dir / GROUPS_FILE).exists():                   # stopped between COMPLETE and the compression
            compress_jsonl(run_dir / GROUPS_FILE)
        print(f"[group] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(stored_path(upstream / SAMPLES_FILE))], upstream_runs=[exp["sample_run"]],
                   expected={STEP: up.get("n_papers")}, compressed=True)
    out, tmp, n = run_dir / GROUPS_FILE, temp_file_for(run_dir / GROUPS_FILE), 0
    with open(tmp, "w", encoding="utf-8") as f:
        for paper_id, rows in iter_paper_samples(exp["sample_run"]):     # n_samples rows each (shared_core.common.answer_runs.batches)
            line = group_line(paper_id, rows, exp["k"], exp[RANKED_LISTS], exp[RANKED_PEOPLE])
            f.write(jsonl_line(check_row(line, FIELDS, f"{GROUPS_FILE} (group)", NESTED)))
            n += 1
    if n != up.get("n_papers"):
        tmp.unlink()
        raise RunConfigError(f"{run_ref(run_dir)}: {n} papers grouped, the sample run has {up.get('n_papers')}")
    tmp.replace(out)
    card = write_run_card(run_dir, written={STEP: n})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(out)                                         # last, as Step 1: 9,108 papers at k 30 are 177 MB plain
    print(f"[group] {run_ref(run_dir)} complete: {n} papers, file {stored_path(out).name}")
    return run_dir
