"""The multiple choice of the measure path (plan v3 step 1): one task per paper and stored order of a kind's
item (the options as the question shows them, the correct letter), asked in batches with one forward pass per
order (llm/scoring.letter_readout_batch: the four letters' probabilities, each letter's token variants, the top
next tokens), one JSON line per order appended as soon as its batch is done, a stopped run continued where it
was. A low letter mass stops the run: the mean of a kind's first MASS_CHECK_ORDERS orders below base.yaml
label.letter_mass_min raises LowLetterMassError (plan_v3_code.md section 5)."""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ....authorship.names import shown_names
from ....authorship.questions.mc4 import LETTERS4, mc4_text, mc_messages
from ....common.config import ConfigError, load_config
from ....common.files import read_jsonl_resume
from ....llm.chat import render_chat
from ....llm.scoring import letter_readout_batch
from ..results import MC_FILE

# The early letter-mass check: the mean mass of a kind's first 256 orders (all of them when the kind has
# fewer) below base.yaml label.letter_mass_min stops the run. 256 orders = 8 batches of 32, about a minute
# on an H200: enough for a stable mean, early enough that a template or prompt fault costs little GPU time.
MASS_CHECK_ORDERS = 256
TOP_TOKENS = 5   # per multiple-choice row: the 5 most probable next tokens (why the mass is low, if it is)


def letter_mass_floor() -> float:
    """base.yaml label.letter_mass_min: the one definition of "the model answers with a letter" (the label
    stage counts an order below it as not correct; here a kind whose first orders average below it stops)."""
    return float(load_config()["label"]["letter_mass_min"])


class LowLetterMassError(RuntimeError):
    """The mean letter mass of a kind's first orders is below label.letter_mass_min: the model does not
    answer with a letter, so its multiple-choice rows would mean nothing. The run stops."""


# ── the multiple choice ──────────────────────────────────────────────────────

def orders_to_ask(items: dict[str, dict[str, dict]], n_orders: int | None) -> int:
    """``n_orders`` checked against the stored orders of every item (default: all of them, four)."""
    stored = min(len(it["orders"]) for its in items.values() for it in its.values())
    n = stored if n_orders is None else int(n_orders)
    if not 1 <= n <= stored:
        raise ConfigError(f"orders must be between 1 and {stored} (the orders stored per item), got {n}")
    return n


def mc_tasks(tokenizer, papers: list[dict], kind: str, items: dict[str, dict], n_orders: int,
             have: set[tuple]) -> list[dict]:
    """One task per (paper with an item) x order not in ``have``: the prompt in the chat template, the
    order (the stored option shown as A, B, C, D) and the letter of the true list."""
    tasks = []
    for p in papers:
        item = items.get(p["paper_id"])
        if item is None:
            continue
        for k in range(n_orders):
            if (p["paper_id"], kind, k) in have:
                continue
            order = [int(i) for i in item["orders"][k]]
            shown = [shown_names(item["options"][i]) for i in order]
            tasks.append({"paper_id": p["paper_id"], "order_index": k, "order": order,
                          "correct_label": LETTERS4[order.index(int(item["correct_index"]))],
                          "prompt": render_chat(tokenizer, mc_messages(mc4_text(p["title"], p["year"], shown)))})
    return tasks


def ask_mc(model, tokenizer, path: Path, papers: list[dict], kind: str, items: dict[str, dict], n_orders: int,
           batch_size: int, resume: bool = True, letter_mass_min: float | None = None) -> float:
    """The letter probabilities of every (paper, order) of ``kind`` not yet in ``path``, ``batch_size``
    prompts per forward pass, one line per order after each batch (``mc_row``). Once the kind's first
    MASS_CHECK_ORDERS orders are written (all of them for a smaller kind), their mean letter mass is
    checked (``check_letter_mass``: below ``letter_mass_min``, default base.yaml label.letter_mass_min,
    the run stops). At the end the mean mass of the kind is printed, a WARNING below the threshold.
    Returns that mean."""
    if letter_mass_min is None:
        letter_mass_min = letter_mass_floor()
    done = read_jsonl_resume(path) if resume else []
    have = {(r["paper_id"], r["kind"], int(r["order_index"])) for r in done}
    tasks = mc_tasks(tokenizer, papers, kind, items, n_orders, have)
    rows = [r for r in done if r["kind"] == kind]
    n_total = len(rows) + len(tasks)
    print(f"[filter] {path.name}: kind {kind}: {len(tasks)} questions to ask ({len(rows)} done)")
    checked = check_letter_mass(kind, rows, n_total, letter_mass_min)
    with open(path, "a", encoding="utf-8") as f:
        for b in tqdm(range(0, len(tasks), batch_size), desc=f"multiple choice ({kind})", unit="batch"):
            part = tasks[b:b + batch_size]
            res = letter_readout_batch(model, tokenizer, [t["prompt"] for t in part], LETTERS4, batch_size=batch_size,
                                       top_k=TOP_TOKENS)
            for t, r in zip(part, res):
                row = mc_row(kind, t, r)
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if not checked:
                checked = check_letter_mass(kind, rows, n_total, letter_mass_min)
    masses = [float(r["mass"]) for r in rows]
    mean = sum(masses) / len(masses) if masses else float("nan")
    print(f"[filter] kind {kind}: mean probability mass on the four letters = {mean:.3f} over {len(masses)} orders")
    if masses and mean < letter_mass_min:
        print(f"[filter] WARNING: the letter mass is below {letter_mass_min} (label.letter_mass_min): the model does not answer with a letter; "
              "these multiple-choice results should not be trusted (the label stage counts such orders as not correct)")
    return mean


def mc_row(kind: str, task: dict, r) -> dict:
    """One line of mc_results.jsonl (MEASURE_MC_KEYS) from a task of ``mc_tasks`` and its
    ``llm.scoring.LetterReadout`` (non-finite probabilities never get here: the readout raises)."""
    return {"paper_id": task["paper_id"], "kind": kind, "order_index": task["order_index"], "order": task["order"],
            "correct_label": task["correct_label"], "probs": r.probs, "mass": r.mass, "chosen": r.chosen,
            "correct": int(r.chosen == task["correct_label"]), "letter_token_probs": r.token_probs,
            "top_tokens": r.top_tokens}


def check_letter_mass(kind: str, rows: list[dict], n_total: int, letter_mass_min: float) -> bool:
    """The early check of the letter mass: once ``rows`` (of one kind, in file order) hold the first
    ``min(MASS_CHECK_ORDERS, n_total)`` orders of the kind, their mean mass below ``letter_mass_min``
    raises LowLetterMassError, naming the next tokens the model prefers (``top_tokens``). Returns True
    when the check was made (passed), False while too few rows are written."""
    n_check = min(MASS_CHECK_ORDERS, n_total)
    if n_check == 0 or len(rows) < n_check:
        return False
    first = rows[:n_check]
    mean = sum(float(r["mass"]) for r in first) / n_check
    if mean < letter_mass_min:
        favourite: dict[str, int] = {}
        for r in first:
            if r.get("top_tokens"):
                tok = r["top_tokens"][0][1]
                favourite[tok] = favourite.get(tok, 0) + 1
        common = ", ".join(f"{t!r} x{n}" for t, n in sorted(favourite.items(), key=lambda x: -x[1])[:3])
        raise LowLetterMassError(
            f"kind {kind}: the mean letter mass of the first {n_check} orders is {mean:.3f}, below "
            f"label.letter_mass_min = {letter_mass_min} (base.yaml): the model does not answer with a letter, so its "
            f"multiple-choice rows would mean nothing. The run stops (plan_v3_code.md section 5)."
            + (f" Most probable next token instead: {common}." if common else "")
            + f" The rows written so far stay in {MC_FILE} (letter_token_probs, top_tokens); check the prompt and "
              "the chat template before a new run (a new --tag).")
    return True
