"""Toy papers, open answers and multiple-choice orders for the analysis tests (no real run is read). The open rows are
scored by the panel itself, as the filter stage stores them, so the stage's rescoring finds no mismatch; the run cards
record the sha256 of the papers file data/prepared/ holds, as the real runs do."""

import json
from functools import lru_cache

import pytest

from elm.authorship.metrics.panel import panel
from elm.common.files import sha256_file
from elm.stages.analysis.inputs import Inputs, score_compare, score_open
from elm.stages.analysis.pipeline import analysis_settings
from elm.stages.filter.results import MC_FILE, NOISE_FILE, OPEN_FILE
from elm.stages.prepare.results import papers_file

LETTERS = "ABCD"
ORDERS = ([0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1])   # the stored option shown as A, B, C, D (0 = true)

# The toy papers: bin, true authors, and the answer (text, finish reason) each one gets.
PAPERS = {
    # the near miss of the plan: "J. Smith" for the true "A. Smith"; B. Jones matched at position 2
    "p_near": ("0-2", ["A. Smith", "B. Jones"], "J. Smith; B. Jones", "stop"),
    # a refusal
    "p_refuse": ("0-2", ["C. Wu", "D. Park", "E. Lee"], "I cannot provide the authors of this paper.", "stop"),
    # a cut answer: the last name is half-written and not scored
    "p_cut": ("3-4", ["Ann Adams", "Bob Brown"], "Xavier Xu; Ann Adams; Yara Yo", "length"),
    # recalled: all three named, the first author first
    "p_r2": ("4097+", ["Li Wei", "Maria Costa", "John Park"], "Li Wei; Maria Costa; John Park", "stop"),
    # a default made-up name, written for two papers of two bins
    "p_dflt1": ("0-2", ["S. Bree", "S. Snoek"], "James A. Hamilton; Sarah L. Thompson", "stop"),
    "p_dflt2": ("4097+", ["Y. Liu", "X. Zhu"], "James A. Hamilton; Y. Liu", "stop"),
    # an empty answer
    "p_empty": ("3-4", ["K. Ota"], "", "stop"),
    # the second true author written first: first_is_any_true 1, fa1 0 (the position question of B4)
    "p_second": ("3-4", ["Ann Lee", "Bo Kim"], "Bo Kim; Ann Lee", "stop"),
}


def toy_papers() -> list[dict]:
    return [{"paper_id": pid, "title": f"Title of {pid}", "year": 2020, "field": "biology", "citations": 1,
             "citation_bin": b, "authors": list(a)} for pid, (b, a, _, _) in PAPERS.items()]


def open_row(pid, text=None, finish_reason=None, batch_id=0):
    """The open row of a measure run for a toy paper: the panel's columns as the filter stage stores them."""
    b, authors, t, f = PAPERS[pid]
    text, finish_reason = (t if text is None else text), (f if finish_reason is None else finish_reason)
    p = panel(authors, text, finish_reason)
    return {"paper_id": pid, "generated_text": text, "finish_reason": finish_reason, "n_tokens": len(text.split()),
            **{k: p[k] for k in ("parse_class", "names", "m", "h", "u", "hr2", "fa1", "first_is_any_true", "exact", "n_names")},
            "own_first_name": None, "batch_id": batch_id}


def mc_rows(pid, wins, kind="team", mass=None, chosen=None):
    """Four orders of one paper: the true letter wins order k when wins[k] (0.7 vs a false 0.2), else loses (0.1 vs
    0.6); ``mass`` per order (default: the sum); ``chosen`` a fixed letter per order (default: the likeliest)."""
    rows = []
    for k, order in enumerate(ORDERS):
        true, false = LETTERS[order.index(0)], LETTERS[order.index(1)]
        probs = {L: 0.05 for L in LETTERS}
        probs[true], probs[false] = (0.7, 0.2) if wins[k] else (0.1, 0.6)
        pick = chosen[k] if chosen else max(probs, key=probs.get)
        rows.append({"paper_id": pid, "kind": kind, "order_index": k, "order": order, "correct_label": true, "probs": probs,
                     "mass": mass[k] if mass else sum(probs.values()), "chosen": pick, "correct": int(pick == true)})
    return rows


def toy_mc():
    """p_near passes 3 of 4 orders (R1 -> known); p_refuse passes 4 (R0 -> known, strong); p_r2 passes 4 (recalled);
    p_dflt1 fails (unknown); p_cut has 2 orders only (incomplete). team_b: p_near fails it (pass under one draw only),
    p_refuse passes it (both)."""
    return (mc_rows("p_near", [1, 1, 0, 1]) + mc_rows("p_refuse", [1, 1, 1, 1]) + mc_rows("p_r2", [1, 1, 1, 1])
            + mc_rows("p_dflt1", [0, 0, 1, 0]) + mc_rows("p_cut", [1, 1, 1, 1])[:2]
            + mc_rows("p_near", [0, 0, 1, 0], kind="team_b") + mc_rows("p_refuse", [1, 1, 1, 1], kind="team_b"))


@lru_cache(maxsize=1)
def papers_sha() -> str:
    return sha256_file(papers_file())


def write_run(folder, files: dict, status="complete", model="Qwen/Qwen3-32B", mode="measure", papers_sha256=None):
    """A filter run folder with ``files`` ({name: rows}) and its run card."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    settings = {"papers_sha256": papers_sha() if papers_sha256 is None else papers_sha256}
    if mode:
        settings["mode"] = mode
    card = {"run_id": folder.name, "model": model, "status": status, "settings": settings}
    (folder / "run.json").write_text(json.dumps(card), encoding="utf-8")
    return folder


def toy_files(noise=True, mc=True):
    files = {OPEN_FILE: [open_row(pid) for pid in PAPERS]}
    if mc:
        files[MC_FILE] = toy_mc()
    if noise:
        # p_near answered the same; p_r2 answered differently (and drops to R1)
        files[NOISE_FILE] = [{**open_row("p_near"), "changed": 0},
                             {**open_row("p_r2", text="Li Wei; Q. Zed; R. Yu; S. Vo"), "changed": 1}]
    return files


@pytest.fixture()
def toy_inputs():
    """Inputs built straight from the toy rows (no files): the open answers scored, the multiple choice per kind, the
    noise re-run and a compare run whose answer to p_refuse named the authors (R0 now, R2 then)."""
    import pandas as pd
    papers = {p["paper_id"]: p for p in toy_papers()}
    files = toy_files()
    opened, _ = score_open(files[OPEN_FILE], papers)
    mc = pd.DataFrame(files[MC_FILE])
    compare = score_compare({"p_refuse": "C. Wu; D. Park; E. Lee", "p_near": " J. Smith; B. Jones "}, papers)
    return Inputs(settings=analysis_settings(), papers=papers, open=opened,
                  mc={k: g.reset_index(drop=True) for k, g in mc.groupby("kind", sort=False)},
                  noise=score_open(files[NOISE_FILE], papers)[0], compare=compare)
