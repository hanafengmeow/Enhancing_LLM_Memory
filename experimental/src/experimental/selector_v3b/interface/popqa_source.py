"""A PopQA cell (one model, one K) read from the stored runs of the branch method-v4 into transfer items
(popqa_items.py), and the frozen columns counted on them. Nothing is fitted; no evaluation file (the answers'
correctness) is opened; the tables hold counts only.

    python -m experimental.selector_v3b.interface.popqa_source --model qwen3-32b --k 8 [--tag popqa-transfer-v1]

    pins            {file: (bytes, sha256)} of popqa/data/offsite.csv at the pinned commit; every file is opened only
                    when it is listed there and has those bytes
    read_cell       the A (binary) run of the cell shard by shard, with the runs its card names as upstream (the
                    merge pool, the forced-start answers) and the model's independent Greedy run
    frozen_tables   the V2 reference (58), B1 and B3 on the items' V2 pairs, chunk by chunk: a ledger row a column

A question text is one item; its scored question ids stay in ``outside``. An item the reference refuses (a candidate
without an A row, or with a start that has no stored answer) is counted and left out of the matrices.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from shared_core.common.config import use_experiment
from shared_core.common.files import write_text_atomic
from shared_core.common.runs import COMPLETE, STARTED, check_settings, file_entry, new_run_dir, write_run_card

from .. import contract, signals, sources
from ..reference import ledger, v2_reference
from ..reference.running import RunningReport
from ..rules import indicators
from . import popqa_items

EXPERIMENT, STUDY, RUNS = "experimental", "selector_v3b", "popqa/data/runs"
SHARD = re.compile(r"_greedy-all\.shard(\d+)of(\d+)$")
CONTROL = "historical control only: its threshold was tuned on the old split's labels"


def parse_manifest(text: str) -> dict[str, tuple[int, str]]:
    """``{path: (bytes, sha256)}`` of the files a backup manifest (offsite.csv) lists."""
    return {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(text.splitlines()) if r["kind"] == "file"}


def pins(commit: str) -> dict[str, tuple[int, str]]:
    """The pins of popqa/data/offsite.csv at ``commit``; RuntimeError when the commit is not in this repository."""
    done = subprocess.run(["git", "-C", str(sources.FOLDER.parent), "show", f"{commit}:popqa/data/offsite.csv"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"popqa/data/offsite.csv at {commit} is not in this repository (branch method-v4)")
    return parse_manifest(done.stdout)


def _file(root: Path, relative: str, pinned: dict) -> Path:
    if relative not in pinned:
        raise sources.SourceError(f"{relative}: not in the backup manifest, so not pinned")
    return sources.verified(root / relative, *pinned[relative])


def _rows(root: Path, relative: str, pinned: dict):
    with gzip.open(_file(root, relative, pinned), "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def _greedy_files(root: Path, model: str) -> list[str]:
    """The model's independent Greedy run: one complete set of shards, by name; anything else is refused."""
    found: dict[int, dict[int, list[str]]] = {}
    for folder in sorted((root / RUNS / "greedy").glob(f"*_{model}_greedy-all.shard*of*")):
        m = SHARD.search(folder.name)
        if m and "smoke" not in folder.name:
            found.setdefault(int(m.group(2)), {}).setdefault(int(m.group(1)), []).append(
                f"{RUNS}/greedy/{folder.name}/greedy.jsonl.gz")
    shards = next(iter(found.values()), {})
    if len(found) != 1 or sorted(shards) != list(range(1, next(iter(found)) + 1)) or any(len(v) != 1
                                                                                         for v in shards.values()):
        raise sources.SourceError(f"{model}: no single complete greedy-all run (greedy shard folders found per "
                                  f"shard count: { {n: {i: len(v) for i, v in s.items()} for n, s in found.items()} })")
    return [paths[0] for _, paths in sorted(shards.items())]


def read_cell(root: Path, cell: dict, pinned: dict, split_version: str) -> dict:
    """``{"items", "outside": {text: {"qids"}}, "counts", "read": [files]}`` of one PopQA cell (an inventory row of
    the signal A), in shard then pool order. Refused: a file that is not pinned or not its pinned bytes, a run card
    of another model, K, pool or prompt, a binary row of a text its shard does not list, a text held twice."""
    model, k, n = cell["model"], cell["K"], cell["expected_shards"]
    folders = [f"{RUNS}/recognize/{cell['run_prefix']}.shard{i}of{n}" for i in range(1, n + 1)]
    cards = [json.loads(_file(root, f"{f}/run.json", pinned).read_text(encoding="utf-8")) for f in folders]
    answer_files = [f"{RUNS}/{u}/candidates.jsonl.gz" for u in cards[0]["upstream_runs"] if u.startswith("answer/")]
    for card in cards:
        s = card["settings"]
        if card["upstream_runs"] != cards[0]["upstream_runs"] or s["model_revision"] != cards[0]["settings"][
                "model_revision"]:
            raise sources.SourceError(f"{cell['run_prefix']}: its shards' cards disagree on upstream runs or on "
                                      "model_revision")
        for name, got, want in (("model", s["model"], model), ("K", s["k"], k), ("pool", s["pool"], cell["pool"]),
                                ("prompt", s["prompt_sha256"], cell["prompt_sha256"])):
            if got != want or card.get("status") != "complete":
                raise sources.SourceError(f"{cell['run_prefix']}: a run card with {name} {got!r} (status "
                                          f"{card.get('status')!r}), the cell has {want!r}")
    read = [f"{f}/run.json" for f in folders]
    merge_file = f"{RUNS}/{cell['pool']}/options.jsonl.gz"
    pools = [list(_rows(root, f"{f}/pools.jsonl.gz", pinned)) for f in folders]
    wanted = {p["text_id"] for shard in pools for p in shard}
    keep = ("candidate", "start", "n_tokens", "token_logps", "forward_sum", "forward_mean")
    greedy_files = _greedy_files(root, model)

    def once(files: list[str], shape) -> tuple[dict, dict]:
        """``({text: its row}, {text: the file it came from})``; a text in two rows or two files is refused."""
        rows, origin = {}, {}
        for file in files:
            for r in _rows(root, file, pinned):
                if r["text_id"] in wanted:
                    if r["text_id"] in rows:
                        raise contract.ContractError(f"PopQA text {r['text_id']!r} is in two files or rows "
                                                     f"({origin[r['text_id']]} and {file})")
                    rows[r["text_id"]], origin[r["text_id"]] = shape(r), file
        return rows, origin

    merge, _ = once([merge_file], lambda r: r)
    answers, answer_of = once(answer_files, lambda r: {"text_id": r["text_id"], "candidates": [
        {f: c[f] for f in keep} for c in r["candidates"]]})
    greedy, greedy_of = once(greedy_files, lambda r: r)
    read += [merge_file, *answer_files, *greedy_files]
    items, outside = [], {}
    c = dict.fromkeys(("texts", "qids", "candidates", "empty_pools", "a_rows", "candidates_without_a",
                       "candidates_with_unknown_path", "greedy_in_pool", "greedy_not_in_pool", "greedy_empty",
                       "greedy_other_spelling"), 0)
    for folder, shard in zip(folders, pools):
        rows: dict[str, list[dict]] = {}
        for r in _rows(root, f"{folder}/binary.jsonl.gz", pinned):
            rows.setdefault(r["question_id"], []).append(r)
        if set(rows) - {p["text_id"] for p in shard}:
            raise contract.ContractError(f"{folder}: binary rows of texts its pools do not list")
        read += [f"{folder}/pools.jsonl.gz", f"{folder}/binary.jsonl.gz"]
        hashes = {"merge": pinned[merge_file][1], "pools": pinned[f"{folder}/pools.jsonl.gz"][1],
                  "binary": pinned[f"{folder}/binary.jsonl.gz"][1]}
        for pool in shard:
            tid = pool["text_id"]
            if tid in outside:
                raise contract.ContractError(f"PopQA text {tid!r} is held by two shards")
            lacking = [name for name, table in (("merge", merge), ("answers", answers), ("greedy", greedy))
                       if tid not in table]
            if lacking:
                raise contract.ContractError(f"PopQA text {tid!r}: no row in {lacking}")
            item, out = popqa_items.item_from_popqa(
                pool, merge[tid], rows.get(tid, []), greedy[tid], answers[tid], split_version=split_version,
                model=model, model_revision=cards[0]["settings"]["model_revision"], k=k, pool_run=cell["pool"],
                greedy_origin="independent_greedy", prompt_hashes={"A": cell["prompt_sha256"]},
                source_hashes={**hashes, "answers": pinned[answer_of[tid]][1], "greedy": pinned[greedy_of[tid]][1]})
            items.append(item)
            outside[tid] = out
            c["texts"] += 1
            c["qids"] += len(out["qids"])
            c["candidates"] += len(item["candidates"])
            c["empty_pools"] += int(not item["candidates"])
            c["a_rows"] += len(rows.get(tid, []))
            c["candidates_without_a"] += sum(1 for x in item["candidates"] if x["a_score"] is None)
            c["candidates_with_unknown_path"] += sum(1 for x in item["candidates"] if x["has_path"] is None)
            state = ("greedy_empty" if not item["incumbents"] else
                     "greedy_in_pool" if item["incumbents"][0]["candidate_id"] is not None else "greedy_not_in_pool")
            c[state] += 1
            c["greedy_other_spelling"] += int("greedy_spelling" in item)
    return {"items": items, "outside": outside, "counts": c, "read": read}


def frozen_tables(items: list[dict], cfg: dict) -> dict:
    """``{"summary", "ledger"}``: the V2 reference, B1 and B3 (no B rates) on the items' V2 pairs, as ledger rows."""
    v2, chunk = cfg["v2"], int(cfg["popqa"]["chunk_items"])
    b1_names, b1_groups = signals.layout(cfg["b1"])
    stages = {"v2": (list(v2_reference.FEATURE_SETS["freq_a_path_span"]), v2_reference.GROUPS),
              "b1": (b1_names, b1_groups), "b3": (list(indicators.names(cfg["b3"])), indicators.groups(cfg["b3"]))}
    running = {s: RunningReport(names, track_zero_filled=s == "v2") for s, (names, _) in stages.items()}
    s = dict.fromkeys(("items", "items_with_pairs", "pairs", "items_refused_by_reference"), 0)
    for start in range(0, len(items), chunk):
        its, ps = [], []
        for item in items[start:start + chunk]:
            s["items"] += 1
            try:
                item_pairs = v2_reference.pairs(item, v2["max_challengers"], v2["allow_equal_frequency"])
            except contract.ContractError:
                s["items_refused_by_reference"] += 1
                continue
            if item_pairs:
                s["items_with_pairs"] += 1
                s["pairs"] += len(item_pairs)
                its.append(item), ps.append(item_pairs)
        if not its:
            continue
        xv, _, keys = v2_reference.matrix(its, ps, "freq_a_path_span")
        xs, _, keys_b1, used = signals.pair_matrix(its, ps, cfg["b1"])
        if keys != keys_b1:
            raise contract.ContractError("B1's rows are not the V2 reference's pairs")
        for key, start_used in zip(keys, used):
            ledger.check_prefix([start_used], key[contract.PAIR_KEY.index("k")])
        running["v2"].add(xv, zero_filled=v2_reference.zero_filled(its, ps, "freq_a_path_span"))
        running["b1"].add(xs)
        running["b3"].add(np.vstack([indicators.pair_indicators(i, p, cfg["b3"], None)[0] for i, p in zip(its, ps)]))
    rows = []
    for stage, (names, groups) in stages.items():
        report = running[stage].rows(requested=names, groups=groups)
        if stage == "b3":
            ledger.exclude(report, indicators.control_only(cfg["b3"]), CONTROL)
        for r in report:
            if stage == "v2" and r["status"] == ledger.DROPPED:
                r["status"], r["reason"] = ledger.FITTED, f"kept by the frozen reference: {r['reason']}"
            rows.append({"stage": stage, **{k: v for k, v in r.items() if k != "requested"}})
    return {"summary": s, "ledger": rows}


def run(model: str, k: int, tag: str) -> Path:
    """Write one cell's transfer check as a run and return its folder (module docstring)."""
    use_experiment(EXPERIMENT)
    cfg = sources.load_config()
    pop = cfg["popqa"]
    cell = sources.require_complete(sources.load_cells(), popqa_items.TASK, model, k, "A")
    pinned = pins(pop["source_commit"])
    out = read_cell(sources.root(pop["root"]) / pop["dir"], cell, pinned, pop["split_version"])
    if (out["counts"]["texts"], out["counts"]["qids"]) != (pop["text_ids"], pop["scoring_ids"]):
        raise contract.ContractError(f"{model} K{k}: {out['counts']['texts']} texts and {out['counts']['qids']} "
                                     f"qids, PopQA has {pop['text_ids']} and {pop['scoring_ids']}")
    settings = {**cfg, "check": {"model": model, "k": k}, "pinned_inputs": [
        {"root": pop["root"], "file": f"{pop['dir']}/{f}", "sha256": pinned[f][1]} for f in out["read"]]}
    run_dir = new_run_dir(STUDY, model, f"{tag}-k{k}")
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, experiment=file_entry(sources.CONFIG_FILE),
                   inputs=[file_entry(sources.CONFIG_DIR / cfg[key]["file"]) for key in ("sources_csv", "evidence_csv")],
                   upstream_runs=[])
    tables = frozen_tables(out["items"], cfg)
    summary = {**out["counts"], **tables["summary"]}
    for name, rows in (("summary.csv", [{"measure": m, "value": v} for m, v in summary.items()]),
                       ("ledger.csv", tables["ledger"])):
        with (run_dir / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    columns = {st: {"columns": sum(1 for r in tables["ledger"] if r["stage"] == st),
                    "with_a_value": sum(1 for r in tables["ledger"] if r["stage"] == st and r["computed"])}
               for st in ("v2", "b1", "b3")}
    card = write_run_card(run_dir, written={"items": summary["items"], "pairs": summary["pairs"]},
                          headline={"summary": summary, "columns": columns})
    write_text_atomic(run_dir / "README.md", "\n".join([
        f"# {card['run_id']}", "", f"selector_v3b: PopQA as a frozen-feature transfer task, {model} K{k}. Every "
        "question text is one item; the columns of the V2 reference, B1 and B3 are counted on its pairs. Nothing "
        "was fitted, normalised, balanced or tuned on PopQA; no evaluation file was opened; counts only.", "",
        f"- texts {summary['texts']}, scored questions {summary['qids']}, pairs {summary['pairs']}",
        f"- code commit: {card.get('git_commit')}", "", "## Files", "", "| File | Holds |", "|---|---|",
        "| `summary.csv` | one row per count (measure, value): texts, scored questions, candidates, A rows, "
        "candidates without A or with unknown path signals, where the Greedy answer is, items and pairs |",
        "| `ledger.csv` | one row per column and stage (v2, b1, b3): group, present, computed, n_rows, n_missing, "
        "missing_rate, n_zero_filled, variance, constant, status, reason |", ""]))
    write_run_card(run_dir, status=COMPLETE)
    return run_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--k", required=True, type=int)
    parser.add_argument("--tag", default="popqa-transfer-v1", help="the run's tag (the K is appended)")
    args = parser.parse_args(argv)
    print(run(args.model, args.k, args.tag))


if __name__ == "__main__":
    main()
