"""The score analysis (README.md), CPU only. ``compute`` reads the experiment file's source (sources/: each paper's
answers) and its baseline (baseline.py: the same model's greedy answer), scores every answer (answers.py), builds each
paper's row (papers.py) and the bin table (tables.py), all in memory; ``run_score`` writes them as a run
(data/runs/score/<date>_<model>_<tag>/, results.py). The same command on a complete run writes nothing.

Refused, before a run folder exists: an experiment file with a key missing or unknown or a value out of range, at any
level; what the source and the baseline refuse (an incomplete set of shards that the file does not name shard by
shard, runs of other input files, a reply in the readers' scope without a label, ...); a baseline kind that does not
fit the source (``same_run`` for a source with its own unpushed answers, and for no other); another ``papers`` than
the one part a steering source's run holds; no paper of the part asked for; a run folder holding other settings.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared_core.common.config import ConfigError
from shared_core.common.files import write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, check_settings, experiment_entry, finished_with_settings, new_run_dir,
                                     run_ref, write_run_card)

from ..common.experiment import load_experiment, load_section
from . import baseline as baseline_
from .answers import score_answer
from .papers import paper_row
from .results import BINS_FILE, PAPERS_FILE, STEP, run_readme, write_table
from .sources import SOURCES, final_answer_rule, has_own_baseline, only_part
from .tables import bin_table

KEYS = ("description", "step", "model", "tag", "source", "baseline", "papers", "bootstrap_n", "bootstrap_level", "seed")
ALL_PAPERS = "all"
PARTS = (ALL_PAPERS, "build", "tune", "test")              # every paper read, or one part of split v3
FINAL_ANSWER = "final answer"                              # the one rule that is the source's own (``rules_of``)
RULES = {                                                  # what a run records about how it read and scored (README.md)
    "names": "split by the core's panel (the prior work's splitter); a name written more than once counts once (the same "
             "text on one line, single spaces, no final full stop)",
    "matching": "the prior work's matcher: levels L1-L4 are a true author named (M); a name matched to nobody, or only at "
                "L5 (the surname alone), is made-up (H); a true author not matched is missed (U); strict M: levels L1-L3",
    "cut answers": "an answer cut at the token limit (finish_reason length) loses its last name, unless it ends in a separator",
    "Answer:": "a leading 'Answer:' is removed",
    "none": "the answer 'none' has no names (M 0, H 0, U all true authors); an item 'none' in a list is no name",
    FINAL_ANSWER: None,                                    # the source's line, at this place (sources.final_answer_rule)
    "per paper": "the mean of each measure over the paper's answers (one an order of its question; one greedy answer)",
    "baseline": "the same model's own greedy answer to the open question, each name once, scored by the same steps",
    "difference": "method minus baseline on the same papers, paired per paper; interval: percentile bootstrap over author blocks",
}


def rules_of(kind: str) -> dict:
    """The rules a run of a ``kind`` source records (settings["rules"]): RULES in their order, the final answer's as
    the source states it. Only starts_names reads the readers' labels; every other kind records that no reader is
    used, so a run never claims a reader that took no part in it."""
    return {k: final_answer_rule(kind) if k == FINAL_ANSWER else v for k, v in RULES.items()}


def load_score_experiment(name: str | Path) -> dict:
    """The settings of a score experiment file: every key of KEYS, of the source kind's section and of the baseline
    kind's section present and none other, each checked."""
    exp = load_experiment(name, STEP, KEYS, ("bootstrap_n",))
    where = exp["file"].name
    if type(exp["seed"]) is not int or exp["seed"] < 0:
        raise ConfigError(f"{where}: seed must be a whole number of at least 0")
    level = exp["bootstrap_level"]
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ConfigError(f"{where}: bootstrap_level must be a number between 0 and 1")
    if exp["papers"] not in PARTS:
        raise ConfigError(f"{where}: papers is one of {PARTS}")
    for key, kinds in (("source", {k: m.KEYS for k, m in SOURCES.items()}), ("baseline", baseline_.KINDS)):
        kind = exp[key].get("kind") if isinstance(exp[key], dict) else None
        if kind not in kinds:
            raise ConfigError(f"{where}: {key}.kind is one of {sorted(kinds)}")
        load_section(exp, key, ("kind", *kinds[kind]))
    kind = exp["source"]["kind"]
    SOURCES[kind].check_section(exp["source"], f"{where}: source")
    baseline_.check_section(exp["baseline"], exp["model"], f"{where}: baseline", has_own_baseline(kind))
    if only_part(kind) not in (None, exp["papers"]):
        raise ConfigError(f"{where}: a {kind} source's run holds the {only_part(kind)} part alone: papers is {only_part(kind)}")
    return exp


def compute(exp: dict) -> dict:
    """Everything a score run holds, in memory, nothing written: ``{"rows": the paper rows, "bins": the bin table,
    "settings", "inputs", "upstream_runs", "answers": counts of the answers scored, "readers": the source's counts
    about the readers' labels}``. ``exp``: ``load_score_experiment``'s."""
    source = SOURCES[exp["source"]["kind"]].load(exp["source"], exp["model"])
    base = baseline_.load_baseline(exp["baseline"], exp["model"], source)
    read = set(source["read_ids"])
    papers = [p for p in source["papers"] if p["paper_id"] in read and exp["papers"] in (ALL_PAPERS, p["part"])]
    if not papers:
        raise ConfigError(f"{exp['file'].name}: no paper of the part {exp['papers']!r} among the {len(read)} papers read")
    rows = []
    for p in papers:
        cache: dict = {}                                    # a paper's orders often give the same answer: scored once

        def scored(text, finish):
            if (text, finish) not in cache:
                cache[(text, finish)] = score_answer(p["authors"], text, finish)
            return cache[(text, finish)]
        answers = source["answers"][p["paper_id"]]
        seen = [a for a in answers if a.read]
        rows.append(paper_row(p, [scored(*base["answers"][p["paper_id"]])], [scored(a.text, a.finish_reason) for a in answers],
                              source["orders"][p["paper_id"]],
                              {"read": len(seen), "rule_agrees": sum(a.rule_agrees for a in seen),
                               "cut_before_final": sum(a.cut_before_final for a in seen)}))
    bins = bin_table(rows, exp["bootstrap_n"], exp["seed"], exp["bootstrap_level"])
    total = bins[-1]
    settings = {"model": exp["model"], "source": dict(exp["source"]), "source_runs": source["settings"], "baseline": dict(exp["baseline"]),
                "baseline_source": base["source"], "papers": exp["papers"], "n_papers": len(rows), "partial": source["partial"],
                "bootstrap": {"n": exp["bootstrap_n"], "seed": exp["seed"], "level": exp["bootstrap_level"], "unit": "author block"},
                "rules": rules_of(exp["source"]["kind"])}
    return {"rows": rows, "bins": bins, "settings": settings, "inputs": source["inputs"],
            "upstream_runs": list(dict.fromkeys([*source["upstream_runs"], *base["upstream_runs"]])),   # each run once
            "answers": {k: total[k] for k in ("baseline_answers", "method_answers", "baseline_answers_no_names", "method_answers_no_names",
                                              "baseline_papers_no_precision", "method_papers_no_precision")},
            "readers": source["readers"]}


def run_score(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None) -> Path:
    """The score run of an experiment file; returns its folder."""
    exp = load_score_experiment(exp_name)
    got = compute(exp)
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    if finished_with_settings(run_dir, got["settings"]):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, got["settings"], accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=got["settings"], **experiment_entry(exp["file"]), inputs=got["inputs"],
                   upstream_runs=got["upstream_runs"], expected={"papers": len(got["rows"])})
    write_table(run_dir, PAPERS_FILE, got["rows"])
    write_table(run_dir, BINS_FILE, got["bins"])
    overall = got["bins"][-1]
    card = write_run_card(run_dir, written={"papers": len(got["rows"]), "bins": len(got["bins"]) - 1}, answers=got["answers"],
                          readers=got["readers"],
                          all_papers={k: overall[k] for k in ("papers", "baseline_m", "method_m", "d_m", "d_m_low", "d_m_high",
                                                              "baseline_recall", "method_recall", "d_recall", "d_recall_low",
                                                              "d_recall_high", "gained", "lost")})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": run_ref(run_dir), **card["written"], **card["all_papers"]}))
    return run_dir
