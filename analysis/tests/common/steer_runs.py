"""Hand-written answers of the two steering experiments for the score tests, beside the six papers of starts_runs.py
(its ``starts`` fixture: a throwaway analysis/ and starts_choice/): a BiPO test run in a throwaway bipo/ (run.json and
answers.jsonl, as bipo.tune.results reads them) and the copy of a CAA answers file in the throwaway
analysis/data/inputs/ with its manifest row. No model runs.

The test papers of starts_runs.PAPERS are p3, p4 and p5. BASELINE, PUSHED, CONTROL: what three settings answered on
them ({paper: (text, finish reason)}): the unpushed ``baseline``, the pushed setting (BiPO: ``bipo-ep20-m1``; CAA:
``real-c1``) and one control (``random-s1``), which no source reads. A row's stored panel is m = 0 and u = the paper's
true authors (a source reads the sum alone); ``edit`` changes the rows before they are written."""

from __future__ import annotations

import gzip
import json

from shared_core.common.files import sha256_file
from starts_runs import PAPERS

TEST_IDS = ["p3", "p4", "p5"]
BASELINE = {"p3": ("Flo Ward", "stop"), "p4": ("I cannot provide the authors of this paper.", "stop"), "p5": ("Ivy Chen; Jo Ki", "length")}
PUSHED = {"p3": ("Flo Ward; Gus Hill", "stop"), "p4": ("Hal Young", "stop"), "p5": ("", "stop")}       # p5: an empty answer
CONTROL = {"p3": ("Zed Nobody", "stop"), "p4": ("Zed Nobody", "stop"), "p5": ("Zed Nobody", "stop")}
BIPO_SETTING, CAA_SETTING = "bipo-ep20-m1", "real-c1"
BIPO_RUN = "2026-11-16_qwen3-32b_test-x"
CAA_COPY = "caa_test_answers.jsonl.gz"
CAA_SOURCE = "data/runs/steer/2026-10-22_qwen3-32b_test_x/answers.jsonl.gz"
TABLE = {"folder": "starts_choice", "inputs": ["papers_all.jsonl"]}
BIPO_SPEC = {"folder": "bipo", "answers_run": f"tune/{BIPO_RUN}", "setting": BIPO_SETTING, "baseline_setting": "baseline",
             "paper_table": TABLE}
CAA_SPEC = {"input": CAA_COPY, "setting": CAA_SETTING, "baseline_setting": "baseline", "paper_table": TABLE}
_PAPER = {p[0]: p for p in PAPERS}


def answers(pushed_setting: str, **change) -> dict:
    """ANSWERS under the experiment's setting ids; ``change``: {paper: (text, finish reason)} for the pushed setting."""
    return {"baseline": dict(BASELINE), pushed_setting: {**PUSHED, **change}, "random-s1": dict(CONTROL)}


def rows(by_setting: dict, setting_column: str, text_column: str, paper_columns: bool) -> list[dict]:
    """One row per setting and paper, setting by setting, with the experiment's column names."""
    out = []
    for setting, by_paper in by_setting.items():
        for pid, (text, finish) in by_paper.items():
            _, citation_bin, block, group, _, authors, _, _ = _PAPER[pid]
            out.append({setting_column: setting, "paper_id": pid,
                        **({"group": group, "block_id": block, "citation_bin": citation_bin} if paper_columns else {}),
                        text_column: text, "finish_reason": finish, "names": [], "m": 0, "h": 0, "u": len(authors)})
    return out


def bipo_run(starts, by_setting: dict | None = None, name: str = BIPO_RUN, model="qwen3-32b", part="test", status="complete",
             kind="answers", shard=None, written=None, step="tune", with_file=True, edit=None) -> str:
    """A BiPO answers run in the throwaway bipo/ beside ``starts``; returns its reference. ``written``: the card's row
    count (default: the rows written); ``with_file`` False: the card alone, as git keeps a run whose data are on
    Hugging Face; ``edit(rows)``: changes the rows in place."""
    mine = rows(by_setting or answers(BIPO_SETTING), "setting", "text", paper_columns=True)
    if edit:
        edit(mine)
    d = starts.root / "bipo" / "data" / "runs" / step / name
    d.mkdir(parents=True)
    card = {"run_id": name, "status": status, "written": {"tune": len(mine) if written is None else written},
            "settings": {"kind": kind, "part": part, "model": model, "train_run": "train/t", "layer": 24, "version": "verbatim",
                         "position": "all", "epochs": [20], "multipliers": [1], "n_random": 1, "batch_size": 2,
                         "max_new_tokens": 96, "shard": shard, "n_papers": len(TEST_IDS)}}
    (d / "run.json").write_text(json.dumps(card), encoding="utf-8")
    if with_file:
        (d / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mine), encoding="utf-8")
    return f"{step}/{name}"


def caa_copy(starts, by_setting: dict | None = None, name: str = CAA_COPY, source: str = CAA_SOURCE, listed=True, edit=None):
    """The copy of a CAA answers file in the throwaway analysis/data/inputs/, with its manifest row (``listed`` False:
    without); returns the copy's path."""
    mine = rows(by_setting or answers(CAA_SETTING), "setting_id", "generated_text", paper_columns=False)
    if edit:
        edit(mine)
    inputs = starts.root / "analysis" / "data" / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with gzip.open(inputs / name, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in mine)
    manifest = inputs / "manifest.csv"
    if not manifest.exists():
        manifest.write_text("file,source,sha256\n", encoding="utf-8")
    if listed:
        with open(manifest, "a", encoding="utf-8") as f:
            f.write(f"{name},{source},{sha256_file(inputs / name)}\n")
    return inputs / name
