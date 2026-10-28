"""The one-time copy check of core/ (2026-10-28; docs/runs/core_copy_check.py, a record, never imported): the copied
core (shared_core) against elm (src/elm) and against CAA's stored results in data/, which are not copied into core.
Writes nothing. Run from the repository root:
    PYTHONPATH=core/src .venv/bin/python docs/runs/core_copy_check.py .
Its printed JSON is recorded in core/README.md ("Copy check")."""
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(sys.argv[1]).resolve()
CORE = REPO / "core"
INP = CORE / "data" / "inputs"

import elm
import shared_core
assert str(REPO / "src" / "elm") in elm.__file__ and str(CORE) in shared_core.__file__, (elm.__file__, shared_core.__file__)
from elm.authorship.metrics import panel as e_panel
from elm.stages.evaluate import stats as e_stats
from elm.stages.evaluate.rescues import best_level as e_best_level
from elm.stages.steer.settings import random_direction as e_dir
from shared_core.authorship.metrics import panel as c_panel
from shared_core.authorship.papers import load_papers
from shared_core.common.config import load_config, read_prompt
from shared_core.stats import paired as c_stats
from shared_core.stats.directions import random_direction as c_dir
from shared_core.stats.rescues import best_level, rescued_lost

out = {}

# (0) the manifest
for r in csv.DictReader((INP / "manifest.csv").open()):
    assert hashlib.sha256((INP / r["file"]).read_bytes()).hexdigest() == r["sha256"], r["file"]

# (i) the prompt: the core's copy, the root's, and the one at Step 1's code commit (run.json git_commit)
step1 = json.loads((REPO / "data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100/run.json").read_text())["git_commit"]
at_step1 = subprocess.run(["git", "-C", str(REPO), "show", f"{step1}:config/prompts/open_question.json"], capture_output=True, check=True).stdout
root_now = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:config/prompts/open_question.json"], capture_output=True, check=True).stdout
core_copy = (CORE / "config/prompts/open_question.json").read_bytes()
out["i_prompt"] = {"step1_commit": step1[:9], "core == step1": core_copy == at_step1, "core == HEAD config/prompts": core_copy == root_now,
                   "read_prompt == file": read_prompt("open_question.json") == core_copy.decode("utf-8"),
                   "sha256": hashlib.sha256(core_copy).hexdigest()}

# (ii) re-score the 9,108 stored Step 1 greedy answers
authors = {p["paper_id"]: p["authors"] for p in load_papers(INP / "papers_9108.csv")}
FIELDS = ("parse_class", "names", "m", "h", "u", "hr2", "fa1", "first_is_any_true", "exact", "n_names")
stored_mis = {f: 0 for f in FIELDS}
elm_mis, level_mis, n = 0, 0, 0
level_counts = {}
for line in (INP / "step1_open_results.jsonl").open():
    row = json.loads(line)
    a = authors[row["paper_id"]]
    c = c_panel.panel(a, row["generated_text"], row["finish_reason"])
    for f in FIELDS:
        same = (c[f] == row[f]) if not isinstance(row[f], float) else (c[f] == row[f] or (np.isnan(c[f]) and np.isnan(row[f])))
        stored_mis[f] += 0 if same else 1
    e = e_panel.panel(a, row["generated_text"], row["finish_reason"])
    elm_mis += 0 if json.dumps(c, sort_keys=True, default=str) == json.dumps(e, sort_keys=True, default=str) else 1
    cl = c_panel.answer_matches(a, row["generated_text"], row["finish_reason"])["levels"]
    el = e_panel.answer_matches(a, row["generated_text"], row["finish_reason"])["levels"]
    level_mis += 0 if cl == el else 1
    for lv in cl:
        level_counts[lv] = level_counts.get(lv, 0) + 1
    n += 1
out["ii_rescore"] = {"answers": n, "mismatches vs stored, per field": stored_mis, "full panel core != elm": elm_mis,
                     "match levels core != elm": level_mis, "pairs per level (core)": dict(sorted(level_counts.items()))}

# (iii) the random control directions, seeds 1..20, layer 24, the vectors' shape
shape = torch.load(REPO / "data/runs/vectors/caa/2026-10-18_qwen3-32b_full2_knr/vectors_mean.pt", map_location="cpu",
                   weights_only=False)["vector"].shape
n_layers, d = int(shape[0]), int(shape[1])
equal = [torch.equal(c_dir(s, n_layers, d)[24], e_dir(s, n_layers, d)[24]) for s in range(1, 21)]
digest = hashlib.sha256(b"".join(c_dir(s, n_layers, d)[24].numpy().tobytes() for s in range(1, 21))).hexdigest()
out["iii_directions"] = {"shape": [n_layers, d], "equal bit for bit (of 20)": sum(equal), "sha256 of the 20 rows": digest}

# (iv) the CAA test's known M against the baseline, from the evaluate run's per-paper table
cfg = load_config()
papers = pd.read_csv(REPO / "data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/papers.csv", dtype={"paper_id": str}, low_memory=False)
SID = "real-c1-mean-L24-a0.1544-p1gen-plus"
part = papers[(papers["setting_id"] == SID) & (papers["group"] == "known")].drop_duplicates("paper_id")
dm, blocks = pd.to_numeric(part["d_m"], errors="coerce"), part["block_id"]
ev = cfg["evaluate"]
core_res = (*c_stats.paired_permutation(dm, ev["n_permutations"], cfg["seed"], blocks=blocks),
            *c_stats.bootstrap_ci(dm, ev["n_bootstrap"], cfg["seed"], ev["ci_level"], blocks=blocks))
elm_res = (*e_stats.paired_permutation(dm, ev["n_permutations"], cfg["seed"], blocks=blocks),
           *e_stats.bootstrap_ci(dm, ev["n_bootstrap"], cfg["seed"], ev["ci_level"], blocks=blocks))
tests = pd.read_csv(REPO / "data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/tests.csv", dtype=str)
row = tests[(tests["setting_id"] == SID) & (tests["group"] == "known") & (tests["variant"] == "all") & (tests["metric"] == "m")
            & (tests["comparison"] == "baseline")].iloc[0]
stored = [row["statistic"], row["p"], row["ci_low"], row["ci_high"]]
out["iv_bootstrap"] = {"n": int(dm.notna().sum()), "blocks": int(c_stats.block_sums(dm, blocks)[0].size),
                       "core (stat, p, lo, hi)": core_res, "core == elm bit for bit": core_res == elm_res,
                       "stored tests.csv": stored, "core printed %.6g == stored": [f"{x:.6g}" for x in core_res] == stored,
                       "per 100 papers": [round(100 * x, 2) for x in (core_res[0], core_res[2], core_res[3])]}

# (v) rescued / lost of the known papers, and the rescued by best match level, from the stored answers
base = papers[papers["setting_id"] == "baseline"].drop_duplicates("paper_id").set_index("paper_id")["m"]
known = part.set_index("paper_id")
resc, lost = rescued_lost(base.reindex(known.index).to_numpy(), known["m"].to_numpy())
texts = {}
with gzip.open(REPO / "data/runs/steer/2026-10-22_qwen3-32b_test_full2_knr_L24/answers.jsonl.gz", "rt") as f:
    for line in f:
        r = json.loads(line)
        if r["setting_id"] == SID:
            texts[r["paper_id"]] = (r["generated_text"], r.get("finish_reason"))
levels = [best_level(c_panel.answer_matches(authors[p], *texts[p])["levels"]) for p in known.index[resc]]
levels_elm = [e_best_level(e_panel.answer_matches(authors[p], *texts[p])["levels"]) for p in known.index[resc]]
rs = pd.read_csv(REPO / "data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/rescues.csv")
srow = rs[(rs["setting_id"] == SID) & (rs["group"] == "known") & (rs["variant"] == "all")].iloc[0]
out["v_rescues"] = {"core rescued, lost": (int(resc.sum()), int(lost.sum())),
                    "core L1..L4": [levels.count(k) for k in (1, 2, 3, 4)], "core == elm levels": levels == levels_elm,
                    "stored": (int(srow["n_rescued"]), int(srow["n_lost"]), [int(srow[f"rescued_L{k}"]) for k in (1, 2, 3, 4)])}
print(json.dumps(out, indent=1, default=str))
