"""The score analysis (README.md), CPU only. ``compute`` reads the experiment file's source (sources/: each paper's
answers) and its baseline (baseline.py: the same model's greedy answer), scores every answer (answers.py), builds each
paper's row (papers.py) and the bin table (tables.py), all in memory; ``run_score`` writes them as a run
(data/runs/score/<date>_<model>_<tag>/, results.py). The same command on a complete run writes nothing.

Refused, before a run folder exists: an experiment file with a key missing or unknown or a value out of range, at any
level; what the source and the baseline refuse (an incomplete set of shards that the file does not name shard by
shard, runs of other input files, a reply in the readers' scope without a label, ...); a baseline kind that does not
fit the source (``same_run`` for a source with its own unpushed answers, and for no other); another ``papers`` than
the one part a steering source's run holds; no paper of the part asked for; a run folder holding other settings.

One experiment file may serve several models, select runs and parts: ``model``, ``select_run`` and ``papers`` given to
``load_score_experiment`` (the command line's --model, --select-run, --papers) replace the file's ``model``, its
source's ``select_run`` (a source without that key refuses it) and its ``papers`` (checked as the file's: a part of
PARTS that the source's runs hold), and are recorded in the run's settings (``overrides``); a
``baseline`` written as ``{by_model: {model: section}}`` is the section of the run's model. A source that declares
TRANSITIONS (recognition_select) also gets, per paper, the gold rows the greedy answer (G) and its one answer (S) match
(shared_core.authorship.metrics.answers.matched_gold_indices: the same reading and panel call as M), retained = G & S,
recovered = S - G, lost = G - S, with retained + lost = baseline M, retained + recovered = method M and recovered -
lost = the difference checked on every paper (a failure refuses the run), and the counts over all papers, over the
papers whose true list is flagged (its ``gold_flags``) and over the others: transitions.csv and run.json
``transitions``. Every other source's run is as before.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared_core.authorship.metrics.answers import TRANSITIONS as TRANSITION_SETS
from shared_core.authorship.metrics.answers import matched_gold_indices, transitions
from shared_core.common.config import ConfigError, check_keys, model_spec
from shared_core.common.files import write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, check_settings, experiment_entry, finished_with_settings, new_run_dir,
                                     run_ref, write_run_card)

from ..common.experiment import load_experiment, load_section
from . import baseline as baseline_
from .answers import score_answer
from .papers import paper_row
from .results import BINS_FILE, PAPERS_FILE, STEP, TRANSITION_COLUMNS, TRANSITION_GROUPS, TRANSITIONS_FILE, run_readme, write_table
from .sources import SOURCES, final_answer_rule, has_own_baseline, only_part
from .tables import bin_table

KEYS = ("description", "step", "model", "tag", "source", "baseline", "papers", "bootstrap_n", "bootstrap_level", "seed")
ALL_PAPERS = "all"
PARTS = (ALL_PAPERS, "build", "tune", "test")              # every paper read, or one part of split v3
BY_MODEL = "by_model"                                      # a baseline section given per model
SELECT_RUN = "select_run"                                  # the source key --select-run replaces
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


def load_score_experiment(name: str | Path, model: str | None = None, select_run: str | None = None,
                          papers: str | None = None) -> dict:
    """The settings of a score experiment file: every key of KEYS, of the source kind's section and of the baseline
    kind's section present and none other, each checked; ``model``, ``select_run`` and ``papers`` replace the file's (module
    docstring) and are recorded in ``overrides`` (absent when neither is given)."""
    exp = load_experiment(name, STEP, KEYS, ("bootstrap_n",))
    where = exp["file"].name
    overrides = {k: v for k, v in {"model": model, SELECT_RUN: select_run, "papers": papers}.items() if v is not None}
    if papers is not None:
        exp["papers"] = papers                             # checked below, as the file's
    if model is not None:
        model_spec(model)                                  # a key of models.yaml, else ConfigError
        exp["model"] = model
    if isinstance(exp["baseline"], dict) and BY_MODEL in exp["baseline"]:
        table = check_keys(exp["baseline"], (BY_MODEL,), f"{where}: baseline")[BY_MODEL]
        if not isinstance(table, dict) or exp["model"] not in table:
            raise ConfigError(f"{where}: baseline.{BY_MODEL} names no baseline of {exp['model']}")
        exp["baseline"] = table[exp["model"]]
    if select_run is not None:
        if not isinstance(exp["source"], dict) or SELECT_RUN not in exp["source"]:
            raise ConfigError(f"{where}: the source has no {SELECT_RUN} to replace")
        exp["source"] = {**exp["source"], SELECT_RUN: select_run}
    if overrides:
        exp["overrides"] = overrides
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


def transition_row(paper: dict, baseline: tuple, method: list, base_m: int, method_m: int, flags: dict) -> dict:
    """The row of results.TRANSITION_COLUMNS of one paper: the gold rows its greedy answer (``baseline``: text, finish
    reason) and its one answer (``method``: the source's answers, exactly one) match, the three sets, their sizes and
    the flags of its true list. ``base_m``, ``method_m``: M of the two answers as scored. Refused (ValueError): more
    than one answer, or a set that breaks an identity (module docstring).

    Worked example: true list Flo Ward, Gus Hill; greedy "Flo Ward; Gus Hill" (G [0, 1]); answer "Gus Hill" (S [1]):
    retained [1], recovered [], lost [0]; 1 + 1 = 2 = baseline M, 1 + 0 = 1 = method M, 0 - 1 = 1 - 2."""
    pid, authors = paper["paper_id"], paper["authors"]
    if len(method) != 1:
        raise ValueError(f"paper {pid}: {len(method)} answers; retained, recovered and lost are defined for one answer a paper")
    g = matched_gold_indices(authors, *baseline)
    sel = matched_gold_indices(authors, method[0].text, method[0].finish_reason)
    t = transitions(g, sel)
    n = {k: len(t[k]) for k in TRANSITION_SETS}
    if (len(g), len(sel)) != (base_m, method_m) or n["retained"] + n["lost"] != base_m or n["retained"] + n["recovered"] != method_m \
            or n["recovered"] - n["lost"] != method_m - base_m:
        raise ValueError(f"paper {pid}: matched gold rows {g} (greedy M {base_m}) and {sel} (method M {method_m}) break the "
                         "identities retained + lost = greedy M, retained + recovered = method M")
    row = {"paper_id": pid, "part": paper["part"], "citation_bin": paper["citation_bin"], "baseline_m": base_m, "method_m": method_m,
           **t, **{f"n_{k}": v for k, v in n.items()}, **flags}
    return {k: row[k] for k in TRANSITION_COLUMNS}


def transition_counts(rows: list[dict]) -> dict:
    """The sets' sizes summed, with the papers, over each group of results.TRANSITION_GROUPS: all papers, the papers
    whose true list holds a repeated string, those with two authors of one surname and first initial, and the papers
    with neither flag."""
    groups = {"all": rows, "gold_repeated": [r for r in rows if r["gold_repeated"]],
              "gold_same_initial": [r for r in rows if r["gold_same_initial"]],
              "unflagged": [r for r in rows if not (r["gold_repeated"] or r["gold_same_initial"])]}
    return {g: {"papers": len(groups[g]), **{k: sum(r[f"n_{k}"] for r in groups[g]) for k in TRANSITION_SETS}} for g in TRANSITION_GROUPS}


def compute(exp: dict) -> dict:
    """Everything a score run holds, in memory, nothing written: ``{"rows": the paper rows, "bins": the bin table,
    "settings", "inputs", "upstream_runs", "answers": counts of the answers scored, "readers": the source's counts
    about the readers' labels}``, and ``"transitions": {"rows", "counts"}`` for a source that declares TRANSITIONS
    only. ``exp``: ``load_score_experiment``'s."""
    module = SOURCES[exp["source"]["kind"]]
    with_transitions = getattr(module, "TRANSITIONS", False)
    source = module.load(exp["source"], exp["model"])
    base = baseline_.load_baseline(exp["baseline"], exp["model"], source)
    read = set(source["read_ids"])
    papers = [p for p in source["papers"] if p["paper_id"] in read and exp["papers"] in (ALL_PAPERS, p["part"])]
    if not papers:
        raise ConfigError(f"{exp['file'].name}: no paper of the part {exp['papers']!r} among the {len(read)} papers read")
    rows, moved = [], []
    for p in papers:
        cache: dict = {}                                    # a paper's orders often give the same answer: scored once

        def scored(text, finish):
            if (text, finish) not in cache:
                cache[(text, finish)] = score_answer(p["authors"], text, finish)
            return cache[(text, finish)]
        answers = source["answers"][p["paper_id"]]
        seen = [a for a in answers if a.read]
        base_scored, method_scored = [scored(*base["answers"][p["paper_id"]])], [scored(a.text, a.finish_reason) for a in answers]
        if with_transitions:
            moved.append(transition_row(p, base["answers"][p["paper_id"]], answers, base_scored[0]["m"], method_scored[0]["m"],
                                        module.gold_flags(p["authors"])))
        rows.append(paper_row(p, base_scored, method_scored,
                              source["orders"][p["paper_id"]],
                              {"read": len(seen), "rule_agrees": sum(a.rule_agrees for a in seen),
                               "cut_before_final": sum(a.cut_before_final for a in seen)}))
    bins = bin_table(rows, exp["bootstrap_n"], exp["seed"], exp["bootstrap_level"])
    total = bins[-1]
    settings = {"model": exp["model"], "source": dict(exp["source"]), "source_runs": source["settings"], "baseline": dict(exp["baseline"]),
                "baseline_source": base["source"], "papers": exp["papers"], "n_papers": len(rows), "partial": source["partial"],
                "bootstrap": {"n": exp["bootstrap_n"], "seed": exp["seed"], "level": exp["bootstrap_level"], "unit": "author block"},
                "rules": rules_of(exp["source"]["kind"])}
    if "overrides" in exp:
        settings["overrides"] = dict(exp["overrides"])
    extra = {"transitions": {"rows": moved, "counts": transition_counts(moved)}} if with_transitions else {}
    return {**extra, "rows": rows, "bins": bins, "settings": settings, "inputs": source["inputs"],
            "upstream_runs": list(dict.fromkeys([*source["upstream_runs"], *base["upstream_runs"]])),   # each run once
            "answers": {k: total[k] for k in ("baseline_answers", "method_answers", "baseline_answers_no_names", "method_answers_no_names",
                                              "baseline_papers_no_precision", "method_papers_no_precision")},
            "readers": source["readers"]}


def run_score(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None, model: str | None = None,
              select_run: str | None = None, papers: str | None = None) -> Path:
    """The score run of an experiment file (``model``, ``select_run``, ``papers``: load_score_experiment's overrides); returns its
    folder. Its tag: ``tag``, else the file's, extended by the source's ``run_tag`` where it has one and by the part
    when ``papers`` is given."""
    exp = load_score_experiment(exp_name, model=model, select_run=select_run, papers=papers)
    got = compute(exp)
    module = SOURCES[exp["source"]["kind"]]
    if tag is None:
        tag = module.run_tag(exp["source"], exp["model"], exp["tag"]) if hasattr(module, "run_tag") else exp["tag"]
        tag += f"-{papers}" if papers is not None else ""  # one file's runs of several parts never share a folder
    run_dir = new_run_dir(STEP, exp["model"], tag)
    if finished_with_settings(run_dir, got["settings"]):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, got["settings"], accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=got["settings"], **experiment_entry(exp["file"]), inputs=got["inputs"],
                   upstream_runs=got["upstream_runs"], expected={"papers": len(got["rows"])})
    write_table(run_dir, PAPERS_FILE, got["rows"])
    write_table(run_dir, BINS_FILE, got["bins"])
    if "transitions" in got:
        write_table(run_dir, TRANSITIONS_FILE, got["transitions"]["rows"])
    overall = got["bins"][-1]
    card = write_run_card(run_dir, written={"papers": len(got["rows"]), "bins": len(got["bins"]) - 1}, answers=got["answers"],
                          readers=got["readers"], **({"transitions": got["transitions"]["counts"]} if "transitions" in got else {}),
                          all_papers={k: overall[k] for k in ("papers", "baseline_m", "method_m", "d_m", "d_m_low", "d_m_high",
                                                              "baseline_recall", "method_recall", "d_recall", "d_recall_low",
                                                              "d_recall_high", "gained", "lost")})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": run_ref(run_dir), **card["written"], **card["all_papers"]}))
    return run_dir
