"""What a run of the tune step writes and how it is read back (the step answers on the tune part or, to confirm one
setting, on the test part: settings["part"]).

    data/runs/tune/<date>_<model>_<tag>/            the answers run (a shard: <tag>.shard<K>of<N>; the merged run: <tag>)
        answers.jsonl     one row per setting and paper (ANSWER_COLUMNS): the answer and its panel
    data/runs/tune/<date>_<model>_<tag>-summary/    the summary run of that answers run (CPU)
        summary.csv       one row per pushed setting and group (SUMMARY_COLUMNS)

The answers and the summary are data: they go to Hugging Face, git keeps run.json and README.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from shared_core.common.files import read_jsonl
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from shared_core.common.shards import SHARD_FIELD

STEP = "tune"
ANSWERS_FILE, SUMMARY_FILE = "answers.jsonl", "summary.csv"

ANSWER_COLUMNS = {
    "setting": "the setting's id (settings.Setting.id: baseline, bipo-ep<k>-m<x>, random-s<seed>-m<x>)",
    "paper_id": "the paper",
    "group": "its group in split v3 (known, notsure, recalled, unknown)",
    "block_id": "its author block in split v3 (the unit the intervals resample)",
    "citation_bin": "its citation bin",
    "text": "the answer, greedy, at most max_new_tokens tokens, special tokens left out",
    "finish_reason": "stop (the model ended it) or length (cut at max_new_tokens)",
    "n_tokens": "the answer's tokens up to its end token",
    "parse_class": "the panel's: clean_list, preamble, refusal, empty or cut_off",
    "n_names": "names the answer gives",
    "names": "those names",
    "m": "M: true authors named (match levels L1-L4)",
    "h": "H: names that are not true authors",
    "u": "U: true authors not named",
    "hr2": "HR2 = (H + U) / (M + H + U)",
    "info": "M / (M + U)",
    "m_strict": "M at levels L1-L3 only (surname + first initial alone, L4, not enough)",
    "best_level": "the best match level (1-4) of the answer's matched names, empty without a match",
    "batch_index": "the batch the answer was generated in (one setting per batch; the same papers share a batch under "
                   "every setting, the baseline among them)",
}
KIND_ANSWERS, KIND_SUMMARY = "answers", "summary"                 # settings["kind"] of the step's two runs
SUMMARY_SUFFIX = "-summary"
SUMMARY_COLUMNS = {
    "setting": "the pushed setting", "kind": "bipo or random", "epoch": "the train run's epoch (bipo)",
    "multiplier": "the strength: the push's length / the reference epoch vector's length",
    "seed": "the random direction's seed (random)", "group": "the papers' group, or all",
    "n": "papers", "m_base": "mean M unpushed", "m": "mean M pushed",
    **{f"{k}_{x}": f"{'mean' if k == 'effect' else 'percentile interval bound (core base.yaml evaluate)'} of the "
                   f"per-paper {x} pushed minus unpushed, author blocks resampled"
       for x in ("m", "m_strict", "h", "hr2", "info", "n_names") for k in ("effect", "ci_low", "ci_high")},
    "p_m": "paired permutation p of effect_m, author blocks' signs flipped together",
    "rescued": "papers with M 0 unpushed and above 0 pushed", "lost": "papers with M above 0 unpushed and 0 pushed",
    **{f"rescued_l{k}": f"rescued papers whose best match is at level L{k}" for k in (1, 2, 3, 4)},
    "controls_above": "bipo rows: how many random controls of the same strength and group reach its effect_m",
    "max_control_effect_m": "bipo rows: the largest effect_m among those controls",
}


def complete_run_dir(ref: str | Path) -> Path:
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there")
    return d


def load_answers(ref: str | Path) -> list[dict]:
    """The rows of a complete answers run that holds every paper: a shard is refused (merge the shards first), and so
    is a summary run."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    # settings["shard"]: None (an unsharded run), {"merged_from": N} (a merged one) or {"k", "n"} (one shard)
    if card["settings"].get("kind") != KIND_ANSWERS or "k" in (card["settings"].get(SHARD_FIELD) or {}):
        raise UpstreamError(f"{ref}: not a whole answers run of the {STEP} step (a shard is merged first)")
    return read_jsonl(d / ANSWERS_FILE)


def load_summary(ref: str | Path) -> pd.DataFrame:
    return pd.read_csv(complete_run_dir(ref) / SUMMARY_FILE)


def run_readme(card: dict) -> str:
    """The README of an answers run or of a summary run (settings kind)."""
    s = card.get("settings") or {}
    head = [f"# {card.get('run_id')}", ""]
    if s.get("kind") == KIND_SUMMARY:
        return "\n".join([*head, f"BiPO tune step, the summary of answers run {s.get('answers_run')}: per pushed setting and "
                          "group its effect against the unpushed baseline on the same papers (paired, author blocks).",
                          "", f"- status: {card.get('status')}; code commit: {card.get('git_commit')}", "",
                          f"## {SUMMARY_FILE}", "", "| Column | Meaning |", "|---|---|",
                          *(f"| {k} | {v} |" for k, v in SUMMARY_COLUMNS.items())]) + "\n"
    return "\n".join([
        *head,
        f"BiPO tune step (bipo/docs/designdoc.md): the vectors of train run {s.get('train_run')} (epochs "
        f"{s.get('epochs')}) at strengths {s.get('multipliers')} x the epoch-{s.get('reference_epoch')} vector's length "
        f"({s.get('reference_norm')}), {s.get('n_random')} random directions per strength, and the unpushed baseline, on "
        f"{s.get('n_papers')} {s.get('part')} papers (shard: {s.get('shard')}); pushed at every position of layer "
        f"{s.get('layer')}.",
        "", f"- status: {card.get('status')}; rows expected {card.get('expected')}, written {card.get('written')}; "
        f"code commit: {card.get('git_commit')}", "",
        f"## {ANSWERS_FILE}", "", "| Column | Meaning |", "|---|---|", *(f"| {k} | {v} |" for k, v in ANSWER_COLUMNS.items()),
    ]) + "\n"
