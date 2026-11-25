"""The evaluate step (starts_choice/docs/designdoc.md), ``run_evaluate``, CPU only: the shard runs of the answer step
named by the experiment file (``answer_tag``, ``shards``) read as one (answer.results.load_shards: exactly one complete
run per shard, the same settings and input, every paper of the input once), the answer each selector returns from each
pool scored against the true authors and compared with the stored greedy answer of the same paper (the reference, as
on tune), and the tables of results.TABLES written into data/runs/evaluate/<date>_<model>_<tag>/. The primary row the
experiment file names is copied into run.json (``primary``): the headline is fixed before the run, never the largest
effect. The logic of experimental/scripts/routes/read.py.

Refused: an experiment file with a key missing or unknown; shard runs that do not fit (load_shards); an input file
whose sha256 or part is not the one the answer runs recorded; a paper of an unknown group or citation bin or without a true
author; a primary row the answer runs cannot give (a pool size not read, a choice not asked at that size, no paper).
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, load_config, model_spec, path
from shared_core.common.files import sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, run_ref, write_run_card)

from ..answer.results import ARMS, CHOICE, GREEDY, SELECTORS, load_input, load_shards, pool_label
from .endpoints import Matches, donors_of, paper_rows, pool_row
from .results import (ALL, BANDS, COVERAGE_FILE, DIRECT_FILE, DONOR_FILE, GROUPS, PAPERS_FILE, POOLS_FILE, PRIMARY_KEYS,
                      STEP, SUMMARY_FILE, run_readme, write_table)
from .tables import Bootstrap, coverage_table, direct_table, donor_table, summary_table

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
KEYS = ("description", "step", "part", "model", "tag", "answer_tag", "shards", "papers", "n_donors", "primary")


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    p = Path(name)
    file = p.resolve() if p.is_file() else EXPERIMENTS_DIR / p
    if not file.is_file():
        raise ConfigError(f"no experiment file {name} (nor {file})")
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    for k in ("shards", "n_donors"):
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    for k in ("description", "part", "tag", "answer_tag", "papers"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    primary = check_keys(exp["primary"], PRIMARY_KEYS, f"{file.name}: primary")
    if set(primary) != set(PRIMARY_KEYS):
        raise ConfigError(f"{file.name}: primary names {', '.join(PRIMARY_KEYS)}")
    if (primary["group"] not in (*GROUPS, ALL) or primary["band"] not in (ALL, *BANDS) or primary["arm"] not in ARMS
            or primary["selector"] not in SELECTORS):
        raise ConfigError(f"{file.name}: primary names an unknown group, band, arm or selector: {primary}")
    model_spec(exp["model"])
    return {**exp, "file": file}


def check_primary(primary: dict, answer_settings: dict, papers: list[dict]) -> None:
    """Refuses a primary row the answer runs cannot give: a pool size they did not read, a choice they did not ask at
    that size, or no paper of that group and band."""
    if primary["k"] not in answer_settings["prefix_ks"]:
        raise RunConfigError(f"the primary row's pool size {primary['k']} is not one of the answer runs' {answer_settings['prefix_ks']}")
    if primary["selector"] == CHOICE and primary["k"] not in answer_settings["choice_ks"]:
        raise RunConfigError(f"the primary row asks the choice at pool size {primary['k']}; the answer runs asked it at "
                             f"{answer_settings['choice_ks']}")
    if not any((primary["group"] == ALL or p["group"] == primary["group"])
               and (primary["band"] == ALL or p["citation_bin"] in BANDS[primary["band"]]) for p in papers):
        raise RunConfigError(f"no paper of group {primary['group']} and band {primary['band']}: the primary row would be empty")


def score_papers(papers: list[dict], shards: dict, n_donors: int, seed: int) -> tuple[list[dict], list[dict], dict[str, int]]:
    """``(the rows of papers.csv, the rows of pools.csv, {paper: the reference's M})`` over every paper, pool and
    selector. Donors are drawn from the input's own papers (the same field and citation bin, another author block)."""
    s = shards["settings"]
    stratum = {}
    for p in papers:
        if p["group"] not in GROUPS:
            raise RunConfigError(f"paper {p['paper_id']} is of the unknown group {p['group']!r} ({', '.join(GROUPS)})")
        stratum.setdefault((p["field"], p["citation_bin"]), []).append(p)
    rows, pools, reference = [], [], {}
    for p in papers:
        pid, score = p["paper_id"], Matches()
        donors = donors_of(p, stratum[(p["field"], p["citation_bin"])], n_donors, seed)
        for arm in ARMS:
            for k in s["prefix_ks"]:
                label = pool_label(arm, k)
                answers = shards["answers"].get(pid, {}).get(label, [])
                pools.append(pool_row(score, p, arm, k, shards["candidates"][pid][label], answers, donors))
                rows += paper_rows(score, p, arm, k, answers, shards["choices"].get(pid, {}).get(label), k in s["choice_ks"])
        reference[pid] = rows[-1]["ref_m"]
        if set(shards["answers"].get(pid, {})) - {GREEDY} - {pool_label(a, k) for a in ARMS for k in s["prefix_ks"]}:
            raise RunConfigError(f"paper {pid} has answers of a pool the settings do not name")
    return rows, pools, reference


def run_evaluate(exp_name: str | Path, tag: str | None = None) -> Path:
    """The evaluate run of an experiment file; the same command on a complete run does nothing. Returns its folder."""
    exp = load_experiment(exp_name)
    papers_file = path("data") / "inputs" / exp["papers"]
    if not papers_file.is_file():
        raise RunConfigError(f"no input file {papers_file}")
    sha = sha256_file(papers_file)
    papers = load_input(papers_file, exp["part"])
    shards = load_shards(exp["answer_tag"], exp["shards"], exp["model"], [p["paper_id"] for p in papers])
    s = shards["settings"]
    if s["papers_sha256"] != sha or s["part"] != exp["part"]:
        raise RunConfigError(f"the answer runs read an input of sha256 {s['papers_sha256'][:12]} on the {s['part']} part; "
                             f"{papers_file.name} has {sha[:12]} and this run is on the {exp['part']} part")
    check_primary(exp["primary"], s, papers)
    ev = load_config()["evaluate"]
    settings = {"answer_tag": exp["answer_tag"], "shards": exp["shards"], "answer_runs": shards["runs"],
                "incomplete_runs_ignored": shards["ignored"], "model": exp["model"], "part": exp["part"],
                "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha, "n_papers": len(papers),
                "n_bootstrap": ev["n_bootstrap"], "ci_level": ev["ci_level"], "seed": s["seed"], "n_donors": exp["n_donors"],
                "primary": exp["primary"]}
    out = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    if finished_with_settings(out, settings):
        print(f"[{STEP}] {run_ref(out)} is complete with these settings: nothing to do")
        return out
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, **experiment_entry(exp["file"]), inputs=[file_entry(papers_file)],
                   upstream_runs=shards["runs"])
    rows, pools, reference = score_papers(papers, shards, exp["n_donors"], s["seed"])
    boot = Bootstrap(ev["n_bootstrap"], s["seed"], ev["ci_level"])
    summary = summary_table(rows, boot)
    for name, table in ((PAPERS_FILE, rows), (POOLS_FILE, pools), (SUMMARY_FILE, summary), (DIRECT_FILE, direct_table(rows, boot)),
                        (COVERAGE_FILE, coverage_table(pools, reference, boot)), (DONOR_FILE, donor_table(pools))):
        write_table(out, name, table)
    primary = next(r for r in summary if all(r[k] == exp["primary"][k] for k in PRIMARY_KEYS))
    headline = {k: primary[k] for k in (*PRIMARY_KEYS, "papers", "ref_m", "m", "d_m", "d_m_low", "d_m_high", "ref_m_total",
                                         "m_total", "recovered_ids", "lost_ids")}
    card = write_run_card(out, primary=headline, written={"papers": len(papers), "rows": len(rows), "pools": len(pools),
                                                          "summary": len(summary)})
    write_text_atomic(out / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(papers), "primary": headline}))
    return out
