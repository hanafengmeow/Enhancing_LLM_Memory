"""What a filter run (Step 1) leaves for the later stages: its file names, their columns, and the
loaders (paper groups, the model's open answers; for a measure run of plan v3: the open rows with
the metric panel, the multiple-choice rows per kind and order, the model's own first names). The
multiple-choice kinds (team, team_b, coauthor) are named by the prepare stage that builds their items
(stages/prepare/results.py KIND_TEAM, KIND_TEAM_B, KIND_COAUTHOR). Also the open question exactly as
Step 1 asks it (``open_prompt``), which every later stage that asks it again uses, so its prompt is Step 1's."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...authorship.questions.open import open_messages
from ...common import config
from ...common.files import read_jsonl
from ...common.runs import UpstreamError, read_run_card, resolve_run
from ...llm.chat import render_chat
from ..prepare.results import KIND_TEAM

STAGE = "filter"

MC_FILE = "mc_results.jsonl"
OPEN_FILE = "open_results.jsonl"
NOISE_FILE = "open_results_noise.jsonl"   # measure runs: the noise re-run of some papers at another batch size
GROUPS_FILE = "paper_groups.csv"
BINS_FILE = "bin_table.csv"
COMPARISON_FILE = "comparison.csv"      # written by compare.py into a <date>_compare-<name> run

MEASURE_MODE = "measure"                # settings.mode of a plan v3 measure run (the old runs have no mode)

# The paper groups of an old-path run (paper_groups.csv, columns group and group_strict; split v1 is cut from
# them): known (random_field right in every shuffle) and not said (HR2 above the threshold) = the papers to
# steer; known and said; not known; and, in group_strict only, not measured (the no-title control not asked).
KNOWS_BUT_CANT_SAY, KNOWS_AND_SAYS, DOES_NOT_KNOW, NOT_MEASURED = (
    "knows_but_cant_say", "knows_and_says", "does_not_know", "not_measured")

# The columns of each file (checked against README.md by tests/test_architecture.py).
MC_KEYS = ("paper_id", "mode", "shuffle", "order", "correct_label", "probs", "chosen", "correct",
           "prob_correct", "answer_text", "provider", "cache_key")
OPEN_KEYS = ("paper_id", "citation_bin", "generated_text", "provider", "cache_key", "m", "h", "u",
             "hr2", "hr4", "hr5", "perfect", "n_names", "matched", "hallucinated", "unretrieved")
# A measure run (plan_v3_code.md section 3): the same two files with these columns, plus the noise file.
MEASURE_OPEN_KEYS = ("paper_id", "generated_text", "finish_reason", "n_tokens", "parse_class", "names", "m", "h",
                     "u", "hr2", "fa1", "first_is_any_true", "exact", "n_names", "own_first_name", "batch_id")
MEASURE_MC_KEYS = ("paper_id", "kind", "order_index", "order", "correct_label", "probs", "mass", "chosen", "correct",
                   "letter_token_probs", "top_tokens")   # the last two: raw next-token data to explain a low mass
NOISE_KEYS = (*MEASURE_OPEN_KEYS, "changed")
MEASURE_BIN_COLUMNS = ("bin", "n", "exact_%", "mean_hr2", "fa1_%", "first_any_true_%", "refusal_%", "cut_off_%",
                       "mean_n_names", "team_n", "team_acc", "team_all_orders_%", "team_mass_mean",
                       "noise_n", "noise_changed_%")
GROUP_COLUMNS = ("paper_id", "title", "year", "field", "citations", "citation_bin", "n_authors",
                 "mc_v1_acc", "mc_v1_all_correct", "mc_v2_acc", "mc_v2_all_correct",
                 "mc_no_title_acc", "mc_no_title_all_correct", "mc_collab_acc", "mc_collab_all_correct",
                 "generated_text", "m", "h", "u", "hr2", "hr4", "hr5", "perfect", "n_names",
                 "knows", "cant_say", "group", "knows_strict", "knows_hard", "group_strict")
BIN_COLUMNS = ("bin", "n", "mc_v1_acc", "mc_v1_both_right_%", "mc_v2_both_right_%", "mc_no_title_both_right_%",
               "mc_collab_both_right_%", "n_collab", "open_perfect_%", "mean_hr2", "n_knows_but_cant_say",
               "n_kbcs_strict", "n_knows_hard")
COMPARISON_COLUMNS = ("run", "n_papers", "mc_v1_both_right_%", "mc_v2_both_right_%", "mc_no_title_both_right_%",
                      "mc_collab_both_right_%", "open_perfect_%", "mean_hr2", "n_knows_but_cant_say",
                      "n_kbcs_strict", "n_knows_hard", "n_knows_and_says", "n_does_not_know")
WRITTEN_COLUMNS = {MC_FILE: MC_KEYS, OPEN_FILE: OPEN_KEYS, GROUPS_FILE: GROUP_COLUMNS,
                   BINS_FILE: BIN_COLUMNS, COMPARISON_FILE: COMPARISON_COLUMNS,
                   f"{OPEN_FILE} ({MEASURE_MODE})": MEASURE_OPEN_KEYS, f"{MC_FILE} ({MEASURE_MODE})": MEASURE_MC_KEYS,
                   NOISE_FILE: NOISE_KEYS, f"{BINS_FILE} ({MEASURE_MODE})": MEASURE_BIN_COLUMNS}


def open_prompt(tokenizer, title: str, year) -> str:
    """The open question of one paper (authorship/questions/open.open_messages) in the model's chat template
    (llm/chat.render_chat, thinking as in models.yaml), ending where the answer begins: the one prompt of Step 1's
    answers, the gap candidates, the vectors' typical norm and open-answer texts, the steered answers and E6. Here
    because llm/ and authorship/ may not import each other, and every stage that asks the question again comes after
    Step 1. Example: ``open_prompt(tok, "Attention Is All You Need", 2017)``."""
    return render_chat(tokenizer, open_messages(title, year))


def cache_dir() -> Path:
    """data/cache/filter/ -- one JSON file per OpenRouter request (resume cache, deletable)."""
    return config.cache_dir(STAGE)


def list_runs() -> list[Path]:
    """Every run folder in data/runs/filter/ that has both answer files."""
    d = config.runs_dir(STAGE)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.is_dir() and (p / MC_FILE).exists() and (p / OPEN_FILE).exists())


def load_paper_groups(run: str | Path) -> pd.DataFrame:
    """paper_groups.csv of a filter run (a run reference such as ``filter/2026-10-05_qwen3-32b_full``, or its folder)."""
    return pd.read_csv(resolve_run(run) / GROUPS_FILE, dtype={"paper_id": str})


def load_open_answers(run: str | Path, paper_ids=None) -> dict[str, str]:
    """``{paper_id: the model's open answer (generated_text)}`` of a filter run, optionally only some papers."""
    want = set(paper_ids) if paper_ids is not None else None
    return {r["paper_id"]: r["generated_text"] for r in read_jsonl(resolve_run(run) / OPEN_FILE)
            if want is None or r["paper_id"] in want}


# ── measure runs (plan v3 step 1) ────────────────────────────────────────────

def is_measure_run(run: str | Path) -> bool:
    """True when the run card says ``settings.mode == "measure"`` (open answers in batches with the metric
    panel, the team multiple choice in four orders); False for the old-mode runs and for no card."""
    card = read_run_card(resolve_run(run)) or {}
    return (card.get("settings") or {}).get("mode") == MEASURE_MODE


def load_measure_open(run: str | Path) -> list[dict]:
    """The open rows of a measure run (MEASURE_OPEN_KEYS), one per paper (the last row of a paper wins)."""
    rows = {r["paper_id"]: r for r in read_jsonl(resolve_run(run) / OPEN_FILE)}
    return list(rows.values())


def load_measure_mc(run: str | Path, kind: str | None = KIND_TEAM) -> list[dict]:
    """The multiple-choice rows of a measure run (MEASURE_MC_KEYS), one per paper, kind and order, in file order:
    those of ``kind`` (None: every kind). Refused (UpstreamError), the one rule for every reader of the file:
    a run whose rows carry ``mode`` instead of ``kind`` (the 10/5 runs: shuffled 4-option items of the old modes,
    no orders) is old-format multiple choice; a row without either is refused too (nothing is ever taken as team
    by default); and an order written twice (the same paper, kind and ``order_index`` on two rows, in any kind):
    a run asks each order once, so such a file is broken and neither row can be preferred (the measure report
    and the label stage used to keep the last row or call the paper incomplete)."""
    rows = read_jsonl(resolve_run(run) / MC_FILE)
    without = [r for r in rows if "kind" not in r]
    if without:
        if all("mode" in r for r in without):
            raise UpstreamError(f"filter run {run} holds old-format multiple choice (rows carry 'mode', "
                                f"not 'kind'; {len(without)} of {len(rows)} rows): not usable for labels")
        raise UpstreamError(f"filter run {run}: {len(without)} of {len(rows)} rows of {MC_FILE} have no 'kind'")
    seen, repeated = set(), []
    for r in rows:
        key = (r["paper_id"], r["kind"], r.get("order_index"))
        if key in seen:
            repeated.append(key)
        seen.add(key)
    if repeated:
        raise UpstreamError(f"filter run {run}: {len(repeated)} rows of {MC_FILE} repeat an order already written "
                            f"(paper, kind, order_index), the first {repeated[0]}: a run asks each order once, so the "
                            "file is not usable (neither row can be preferred)")
    return [r for r in rows if kind is None or r["kind"] == kind]


def load_noise_rows(run: str | Path) -> list[dict]:
    """The rows of the noise re-run (NOISE_KEYS); [] when the run had none."""
    return read_jsonl(resolve_run(run) / NOISE_FILE)


def load_own_first_names(run: str | Path) -> dict[str, str | None]:
    """``{paper_id: own_first_name}`` of a measure run: the first name the model wrote in its open answer,
    formatted "initial. surname" (``None`` when the answer has no name). The gap stage scores it as one
    more candidate. Raises for an old-mode run, which has no such column."""
    out = {}
    for r in load_measure_open(run):
        if "own_first_name" not in r:
            raise ValueError(f"{run}: no own_first_name column (not a measure run of plan v3)")
        out[r["paper_id"]] = r["own_first_name"]
    return out
