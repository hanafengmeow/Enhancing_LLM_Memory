"""Toy filter and gap runs for the label tests, written into a temporary folder (no real run is read). Their run
cards record the sha256 of the prepared files data/prepared/ holds (papers, team items, candidates), as the real
runs do, so the label stage's input checks pass; the tests of those checks change them."""

import json
from functools import lru_cache
from types import SimpleNamespace

import pandas as pd
import pytest

from elm.stages.filter.results import MC_FILE, OPEN_FILE
from elm.stages.gap.results import CANDIDATE_LOGP_FILE
from elm.stages.label.inputs import input_hashes
from elm.stages.prepare.results import KIND_TEAM

LETTERS = "ABCD"
# The four orders of plan v3 (ABDC, BCAD, CDBA, DACB): the stored option shown as A, B, C, D (0 = the true list).
ORDERS = ([0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1])


def mc_rows(pid, p_true, best_false, mass=None, chosen_team=None, kind="team"):
    """Four team orders of one paper: the true letter's probability, the best false option's, the letter
    mass (default: the sum) and the stored option the model chose (default: the likeliest letter)."""
    rows = []
    for k, order in enumerate(ORDERS):
        true = LETTERS[order.index(0)]
        best = LETTERS[order.index(1)]
        probs = {L: 0.01 for L in LETTERS}
        probs[true], probs[best] = p_true[k], best_false[k]
        team = chosen_team[k] if chosen_team else (0 if p_true[k] > best_false[k] else 1)
        chosen = LETTERS[order.index(team)]
        rows.append({"paper_id": pid, "kind": kind, "order_index": k, "order": order, "correct_label": true,
                     "probs": probs, "mass": mass[k] if mass else sum(probs.values()), "chosen": chosen,
                     "correct": int(chosen == true)})
    return rows


def open_row(pid, m, h, u, fa1=0, **extra):
    hr2 = (h + u) / (m + h + u)
    return {"paper_id": pid, "m": m, "h": h, "u": u, "hr2": hr2, "fa1": fa1, "parse_class": "clean_list",
            "own_first_name": "X. Own", **extra}


def gap_rows(pid, true, false, own=None, author_first=()):
    rows = [{"paper_id": pid, "candidate_index": 0, "per_name_logp": true}]
    rows += [{"paper_id": pid, "candidate_index": i, "per_name_logp": f} for i, f in enumerate(false, 1)]
    if own is not None:
        rows.append({"paper_id": pid, "candidate_index": -1, "per_name_logp": own})
    rows += [{"paper_id": pid, "candidate_index": j, "kind": "author_first", "per_name_logp": lp}
             for j, lp in enumerate(author_first)]
    return rows


@lru_cache(maxsize=1)
def hashes() -> dict:
    """The sha256 of the prepared files (label/inputs.input_hashes), computed once."""
    return input_hashes()


def filter_settings(**changed) -> dict:
    """The settings of a measure run that read today's papers file and team items (``changed`` replaces some)."""
    return {"mode": "measure", "papers_sha256": hashes()["papers_sha256"],
            "items_sha256": {KIND_TEAM: hashes()["mc_team_sha256"]}, **changed}


def gap_settings(filter_run, **changed) -> dict:
    """The settings of a gap run that scored ``filter_run``'s own first names with today's prepared files."""
    return {"mode": "candidates", "filter_run": str(filter_run.resolve()), "papers_sha256": hashes()["papers_sha256"],
            "candidates_sha256": hashes()["candidates_sha256"], **changed}


def write_run(folder, files, model="qwen/qwen3-32b", status="complete", settings=None, **card):
    """A run folder with ``files`` ({name: rows}) and a run card; the settings default to a filter run's."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    card = {"run_id": folder.name, "model": model, "status": status,
            "settings": filter_settings() if settings is None else settings, **card}
    (folder / "run.json").write_text(json.dumps(card), encoding="utf-8")
    return folder


# ── the toy data set: 12 floor-bin papers (1 pass), 6 in 257-512, 3 in 4097+, 3 incomplete in 3-4 ──

def toy_papers():
    rows = [("a%02d" % i, "0-2", "biology") for i in range(1, 13)]
    rows += [(f"b{i}", "257-512", "chemistry") for i in range(1, 7)]
    rows += [(f"c{i}", "4097+", "physics") for i in range(1, 4)]
    rows += [(f"d{i}", "3-4", "biology") for i in range(1, 4)]
    return pd.DataFrame(rows, columns=["paper_id", "citation_bin", "field"])


HIGH, LOW = [0.7, 0.6, 0.8, 0.9], [0.1, 0.2, 0.1, 0.05]        # true letter wins every order / loses every order
PASS3 = [0.7, 0.6, 0.3, 0.9]                                  # loses the third order (best false 0.5 there)
FALSE3 = [0.2, 0.3, 0.5, 0.05]


def toy_filter_files():
    opens, mcs = [], []
    # floor bin: a01 passes (a = 4), the others fail (a = 0 or 1)
    for i in range(1, 13):
        pid = "a%02d" % i
        opens.append(open_row(pid, 0, 3, 3, first_is_any_true=0, names=["X. One", "Y. Two"], hallucinated=["X. One", "Y. Two"]))
        mcs += mc_rows(pid, HIGH if i == 1 else ([0.6, 0.1, 0.1, 0.1] if i == 2 else LOW),
                       [0.2, 0.5, 0.5, 0.5] if i == 2 else ([0.2] * 4 if i == 1 else [0.5] * 4))
    # 257-512: b1 R1 pass (a = 3) -> known; b2 R2 strong -> recalled; b3 R0 a = 2 -> notsure; b4 R0 a = 3 but one
    # low-mass order -> a = 2 -> notsure; b5 R2 -> recalled; b6 R1 a = 1 -> unknown
    opens += [open_row("b1", 1, 2, 4, fa1=1, first_is_any_true=1), open_row("b2", 3, 0, 1, fa1=1),
              open_row("b3", 0, 2, 2), open_row("b4", 0, 1, 2), open_row("b5", 4, 0, 0, fa1=1), open_row("b6", 1, 3, 3)]
    mcs += mc_rows("b1", PASS3, FALSE3) + mc_rows("b2", HIGH, [0.1] * 4)
    mcs += mc_rows("b3", [0.6, 0.6, 0.2, 0.2], [0.3, 0.3, 0.5, 0.5], chosen_team=[0, 0, 2, 2])
    mcs += mc_rows("b4", [0.7, 0.6, 0.8, 0.3], [0.2, 0.3, 0.1, 0.5], mass=[0.95, 0.95, 0.4, 0.95])
    mcs += mc_rows("b5", HIGH, [0.1] * 4) + mc_rows("b6", [0.6, 0.1, 0.1, 0.1], [0.2, 0.6, 0.6, 0.6], chosen_team=[0, 3, 3, 3])
    # 4097+: c1 R2 -> recalled; c2 R0 strong -> known; c3 R0 fail -> unknown
    opens += [open_row("c1", 2, 0, 0, fa1=1), open_row("c2", 0, 2, 2), open_row("c3", 0, 2, 2)]
    mcs += mc_rows("c1", HIGH, [0.1] * 4) + mc_rows("c2", HIGH, [0.1] * 4) + mc_rows("c3", LOW, [0.5] * 4)
    # 3-4: incomplete multiple choice -> no outcome, notsure: d1 (R2!) has 3 orders, d2 has 2 (an order written
    # twice is refused by the filter loader before any label, test_results.py), d3 has an open answer and no team
    # order at all
    opens += [open_row("d1", 3, 0, 0, fa1=1), open_row("d2", 0, 2, 2), open_row("d3", 0, 2, 2)]
    mcs += mc_rows("d1", HIGH, [0.1] * 4)[:3]
    mcs += mc_rows("d2", HIGH, [0.1] * 4)[:2]
    # the second draw (kind team_b) for 8 papers: a01 passes under both; b1 (pass), b2 (recalled, strong) and
    # c3 (fail) fail under it; b3 (uncertain) and b6 (fail) pass under it; c2 has only 3 team_b orders
    # (incomplete second draw); d1 has a complete second draw but an incomplete first one
    b = "team_b"
    mcs += mc_rows("a01", HIGH, [0.2] * 4, kind=b) + mc_rows("b1", LOW, [0.5] * 4, kind=b)
    mcs += mc_rows("b2", LOW, [0.5] * 4, kind=b) + mc_rows("b3", HIGH, [0.1] * 4, kind=b)
    mcs += mc_rows("b6", PASS3, FALSE3, kind=b) + mc_rows("c2", HIGH, [0.1] * 4, kind=b)[:3]
    mcs += mc_rows("c3", LOW, [0.5] * 4, kind=b) + mc_rows("d1", HIGH, [0.1] * 4, kind=b)
    return {OPEN_FILE: opens, MC_FILE: mcs}


def toy_gap_files():
    rows = gap_rows("a01", [-1.0, -2.0, -3.0], [[-3.0, -2.0, -3.0], [-5.0, -4.0, -3.0], [-4.0, -3.0, -3.0]],
                    own=[-0.5], author_first=[[-1.0], [-0.8], [-2.5]])
    rows += gap_rows("b1", [-2.0, -2.0], [[-2.0, -1.0], [-4.0, -3.0]])          # no own name, no author_first
    rows += gap_rows("c3", [-2.0], [])                                           # no false teams: NaN margins
    return {CANDIDATE_LOGP_FILE: rows}


@pytest.fixture()
def toy(tmp_dir):
    """The builders plus a toy filter run and a toy gap run already written into ``tmp_dir``."""
    if None in hashes().values():
        pytest.skip("data/prepared lacks papers_9108.csv, mc_team.jsonl or candidates.jsonl")
    filter_run = write_run(tmp_dir / "filter_toy", toy_filter_files())
    gap_run = write_run(tmp_dir / "gap_toy", toy_gap_files(), settings=gap_settings(filter_run))   # scored its own names
    return SimpleNamespace(mc_rows=mc_rows, open_row=open_row, gap_rows=gap_rows, write_run=write_run,
                           filter_settings=filter_settings, gap_settings=gap_settings, hashes=hashes(),
                           papers=toy_papers(), filter_run=filter_run, gap_run=gap_run, dir=tmp_dir)
