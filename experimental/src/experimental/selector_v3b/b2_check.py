"""The check of B2 on real pairs, on CPU: one of A's exported views (build and tune items of one model and K, with A's
own pairs) joined with the complete B run of the same cell, every stage's columns computed on the same pairs with and
without the votes. It fits nothing, opens no file of true authors, reads no test paper, and writes counts only.

    python -m experimental.selector_v3b.b2_check --model llama-3.3-70b --k 8 [--tag b2-real-v1]

    read_view     the view's items through interface.a_records (the split decides the part) and A's pair records,
                  each compared with its item
    vote_tables   every shard of the cell's B run from the pinned inventory: audited windows, one vote table a paper
    compare       the V2 reference (58), B1, B2 with and without votes, B3 with and without B rates, chunk by chunk:
                  a ledger row per column and stage, a with/without row per B2 and B3 column, and the counts

An item whose pool has no vote table, or whose vote table is another pool's, keeps its rows with NaN in the vote
columns and is counted; nothing is dropped and nothing missing becomes a zero. The run writes summary.csv,
ledger.csv, with_without.csv, b_audit.csv and filters.csv under data/runs/selector_v3b/.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from shared_core.common.config import use_experiment
from shared_core.common.files import sha256_file, write_text_atomic
from shared_core.common.runs import COMPLETE, STARTED, check_settings, file_entry, new_run_dir, write_run_card

from . import adapter, contract, signals, sources
from .interface import a_records
from .reference import ledger, v2_reference
from .reference.running import RunningReport
from .rules import indicators
from .votes import cells, features, tables

EXPERIMENT, STUDY = "experimental", "selector_v3b"
ITEMS_FILE, PAIRS_FILE = "items_enriched.jsonl.gz", "pairs.jsonl.gz"
CONTROL = "historical control only: its threshold was tuned on the old split's labels"
FILES = {
    "summary.csv": "one row per count (measure, value): items, pairs by part, items and pairs with and without a "
                   "vote table, pools that differ, A's pairs against B's own, anomalies",
    "ledger.csv": "one row per column and stage (v2, b1, b2_with, b2_without, b3_with, b3_without): group, present, "
                  "computed, n_rows, n_missing, missing_rate, n_zero_filled, variance, constant, status, reason",
    "with_without.csv": "one row per B2 and B3 column: rows, missing cells with and without votes, cells that have "
                        "a value only with votes, only without, and cells whose two values differ",
    "b_audit.csv": "one row per count of the B run (measure, value): papers, windows, each window status, repeated "
                   "and unmatched fields, short and empty pools, candidates by state",
    "filters.csv": "every filter: step, reason, rows in, rows out, rows dropped",
}


def read_view(folder: Path, pins: dict | None, split: dict, a_schema: dict, log: contract.FilterLog):
    """``({item id: item}, {item id: its pairs})`` of one views_v1 folder, in the view's order. ``pins`` is
    {file: {bytes, sha256}} (None only for a view a test wrote). Refused: a file that is not the pinned bytes, a test
    item, an item held twice, pair records of an item the view does not hold or split in two runs of rows, and
    whatever a_records refuses."""
    folder = Path(folder)

    def opened(name: str):
        file = folder / name if pins is None else sources.verified(folder / name, pins[name]["bytes"],
                                                                   pins[name]["sha256"])
        return gzip.open(file, "rt", encoding="utf-8")

    items: dict[str, dict] = {}
    with opened(ITEMS_FILE) as fh:
        n_rows = 0
        for line in fh:
            n_rows += 1
            item = a_records.items_from_a_items([json.loads(line)], split, a_schema=a_schema)[0][0]
            if item["item_id"] in items:
                raise contract.ContractError(f"view item {item['item_id']!r} twice")
            items[item["item_id"]] = item
    log.record("view items", "items of the view (a test item is refused, never skipped)", n_rows, len(items))
    pairs: dict[str, list[dict]] = {i: [] for i in items}
    n_records, done = 0, set()
    with opened(PAIRS_FILE) as fh:
        for item_id, group in itertools.groupby((json.loads(line) for line in fh), key=lambda r: r["item_id"]):
            records = list(group)
            n_records += len(records)
            if item_id not in items or item_id in done:
                raise contract.ContractError(f"pair records of {item_id!r}: not an item of the view, or split in "
                                             "two runs of rows")
            done.add(item_id)
            pairs[item_id] = a_records.pairs_from_a_pair_records(records, items[item_id])
    log.record("view pairs", "A's pair records, each compared with its item", n_records,
               sum(len(p) for p in pairs.values()))
    return items, pairs


def vote_tables(cell: dict, evidence: dict, split: dict, cfg: dict, log: contract.FilterLog):
    """``({paper: its vote table}, [{measure, value}])`` over every shard of a complete Paper B cell."""
    votes: dict[str, list[dict]] = {}
    counts: dict[str, int] = {"papers": 0, "windows": 0, "repeated_fields": 0, "unmatched_fields": 0,
                              "short_pools": 0, "empty_pools": 0, "candidates": 0}
    for shard in range(1, cell["expected_shards"] + 1):
        read = cells.read_cell_shard(cell, shard, evidence, split)
        log.rows += [{**r, "step": f"shard {shard} {r['step']}"} for r in read["log"].rows]
        for pid, paper in read["papers"].items():
            if pid in votes:
                raise contract.ContractError(f"paper {pid} is held by two shards of {cell['run_prefix']}")
            audit = tables.audit_windows(paper, read["windows"][pid], cfg["b2"], cell["K"])
            table = tables.vote_table(paper, read["windows"][pid], cfg["b2"], cell["K"], model=cell["model"])
            votes[pid] = table
            counts["papers"] += 1
            for key in ("windows", "repeated_fields", "unmatched_fields"):
                counts[key] += audit[key]
            counts["short_pools"] += int(0 < audit["n"] < cfg["b2"]["group_size"])
            counts["empty_pools"] += int(audit["empty_pool"])
            for status, n in audit["statuses"].items():
                counts[f"status_{status}"] = counts.get(f"status_{status}", 0) + n
            counts["candidates"] += len(table)
            for row in table:
                counts[f"candidates_{row['state']}"] = counts.get(f"candidates_{row['state']}", 0) + 1
    return votes, [{"measure": k, "value": v} for k, v in counts.items()]


def _same_pool(item: dict, table: list[dict]) -> bool:
    """The vote table is this item's: its view and, in order, its candidates' ids and texts."""
    return ([(t["candidate_id"], t["text"]) for t in table] == [(c["candidate_id"], c["text"])
                                                                for c in item["candidates"]]
            and all((t["item_id"], t["k"], t["model"]) == (item["item_id"], item["k"], item["model"]) for t in table))


def compare(items: dict, pairs: dict, votes: dict, cfg: dict, chunk: int) -> dict:
    """The tables of one cell (module docstring): ``{"summary", "ledger", "with_without"}``. ``votes`` maps an item
    id to its vote table; an item without one, or with another pool's, keeps NaN in its vote columns."""
    v2, ids = cfg["v2"], list(items)
    b1_names, b1_groups = signals.layout(cfg["b1"])
    b3_names = list(indicators.names(cfg["b3"]))
    stages = {"v2": (list(v2_reference.FEATURE_SETS["freq_a_path_span"]), v2_reference.GROUPS),
              "b1": (b1_names, b1_groups),
              "b2_with": (list(features.FEATURE_NAMES), features.GROUPS),
              "b2_without": (list(features.FEATURE_NAMES), features.GROUPS),
              "b3_with": (b3_names, indicators.groups(cfg["b3"])),
              "b3_without": (b3_names, indicators.groups(cfg["b3"]))}
    running = {s: RunningReport(names, track_zero_filled=s == "v2") for s, (names, _) in stages.items()}
    moved = {s: np.zeros((3, len(stages[f"{s}_with"][0])), dtype=np.int64) for s in ("b2", "b3")}
    s = dict.fromkeys(("items", "items_with_pairs", "pairs", "pairs_build", "pairs_tune", "items_with_votes",
                       "items_without_votes", "items_empty_pool", "items_pool_mismatch", "pairs_with_votes",
                       "pairs_without_votes", "items_pairs_equal_to_b", "items_pairs_differ_from_b",
                       "items_refused_by_reference", "pairs_refused_by_reference", "rates_outside_0_1",
                       "intervals_inverted", "items_votes_refused"), 0)
    for start in range(0, len(ids), chunk):
        its, ps, tabs = [], [], []
        for item_id in ids[start:start + chunk]:
            item, item_pairs, table = items[item_id], pairs[item_id], votes.get(item_id)
            s["items"] += 1
            s["items_empty_pool"] += int(not item["candidates"])
            if table is not None and not _same_pool(item, table):
                s["items_pool_mismatch"] += 1
                table = None
            s["items_with_votes" if table is not None else "items_without_votes"] += 1
            bad = [(not 0.0 <= row["b_rate"] <= 1.0, row["b_rate_low"] > row["b_rate_high"]) for row in table or []]
            s["rates_outside_0_1"] += sum(b[0] for b in bad)     # every joined vote table, pairs or not
            s["intervals_inverted"] += sum(b[1] for b in bad)
            if any(b[0] or b[1] for b in bad):                   # such a table is not used: its item keeps NaN
                s["items_with_votes"], s["items_without_votes"] = s["items_with_votes"] - 1, s["items_without_votes"] + 1
                s["items_votes_refused"] += 1
                table = None
            try:
                own = v2_reference.pairs(item, v2["max_challengers"], v2["allow_equal_frequency"])
            except contract.ContractError:                   # no A or no path signal for a candidate: counted
                s["items_refused_by_reference"] += 1
                s["pairs_refused_by_reference"] += len(item_pairs)
                continue
            same = [contract.pair_key(p) for p in own] == [contract.pair_key(p) for p in item_pairs]
            s["items_pairs_equal_to_b" if same else "items_pairs_differ_from_b"] += 1
            if item_pairs:
                s["items_with_pairs"] += 1
                s["pairs"] += len(item_pairs)
                s[f"pairs_{item['part']}"] += len(item_pairs)
                s["pairs_with_votes" if table is not None else "pairs_without_votes"] += len(item_pairs)
                its.append(item), ps.append(item_pairs), tabs.append(table)
        if not its:
            continue
        xv, _, keys = v2_reference.matrix(its, ps, "freq_a_path_span")
        xs, _, keys_b1, used = signals.pair_matrix(its, ps, cfg["b1"])
        if keys != keys_b1 or keys != [contract.pair_key(p) for item_pairs in ps for p in item_pairs]:
            raise contract.ContractError("the stages' rows are not the same ordered pairs")
        for key, start_used in zip(keys, used):
            ledger.check_prefix([start_used], key[contract.PAIR_KEY.index("k")])
        parts = {"b2_with": [], "b2_without": [], "b3_with": [], "b3_without": []}
        for item, item_pairs, table in zip(its, ps, tabs):
            parts["b2_with"].append(features.pair_vote_features(item, item_pairs, table)[0])
            parts["b2_without"].append(features.pair_vote_features(item, item_pairs, None)[0])
            parts["b3_with"].append(indicators.pair_indicators(item, item_pairs, cfg["b3"], features.b_rates(table))[0])
            parts["b3_without"].append(indicators.pair_indicators(item, item_pairs, cfg["b3"], None)[0])
        mats = {"v2": xv, "b1": xs, **{k: np.vstack(v) for k, v in parts.items()}}
        running["v2"].add(xv, zero_filled=v2_reference.zero_filled(its, ps, "freq_a_path_span"))
        for stage in running:
            if stage != "v2":
                running[stage].add(mats[stage])
        for stage in ("b2", "b3"):
            with_, without = mats[f"{stage}_with"], mats[f"{stage}_without"]
            has_w, has_wo = ~np.isnan(with_), ~np.isnan(without)
            moved[stage] += np.vstack([(has_w & ~has_wo).sum(0), (~has_w & has_wo).sum(0),
                                       (has_w & has_wo & (with_ != without)).sum(0)])
    rows = []
    for stage, (names, groups) in stages.items():
        report = running[stage].rows(requested=names, groups=groups)
        if stage.startswith("b3"):
            ledger.exclude(report, indicators.control_only(cfg["b3"]), CONTROL)
        for r in report:
            if stage == "v2" and r["status"] == ledger.DROPPED:
                r["status"], r["reason"] = ledger.FITTED, f"kept by the frozen reference: {r['reason']}"
            rows.append({"stage": stage, **{k: v for k, v in r.items() if k != "requested"}})
    by = {(r["stage"], r["feature"]): r for r in rows}
    with_without = [{"stage": stage, "feature": name, "n_rows": by[(f"{stage}_with", name)]["n_rows"],
                     "n_missing_with": by[(f"{stage}_with", name)]["n_missing"],
                     "n_missing_without": by[(f"{stage}_without", name)]["n_missing"],
                     "cells_gained_with_votes": int(moved[stage][0, j]),
                     "cells_lost_with_votes": int(moved[stage][1, j]),
                     "cells_differing_where_both_have_a_value": int(moved[stage][2, j])}
                    for stage in ("b2", "b3") for j, name in enumerate(stages[f"{stage}_with"][0])]
    s["anomalies"] = (s["rates_outside_0_1"] + s["intervals_inverted"] + s["items_refused_by_reference"]
                      + s["items_pool_mismatch"] + s["items_pairs_differ_from_b"])
    return {"summary": s, "ledger": rows, "with_without": with_without}


def _write_csv(file: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(model: str, k: int, tag: str) -> Path:
    """Write the check of one cell as a run and return its folder (module docstring)."""
    use_experiment(EXPERIMENT)
    cfg = sources.load_config()
    evidence, inventory = sources.load_evidence(), sources.load_cells()
    views, name = cfg["a_views"], f"{model}_k{k}"
    if name not in views["cells"]:
        raise sources.UnavailableCell(f"{name}: no pinned view of A (settings a_views.cells)")
    cell = cells.require_paper_b_cell(model, k, inventory)
    folder = sources.root(views["root"]) / views["dir"] / name
    schema_path = "experimental/config/selector_v3a/schema_selector_v3_1.json"
    if sha256_file(folder / "schema.json") != cfg["a_interface"]["versions"][views["schema"]][schema_path]:
        raise sources.SourceError(f"{name}: the view's schema.json is not A's schema of {views['schema']}")
    a_schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    split_cfg = cfg["split"]
    split = adapter.load_split(sources.pinned(split_cfg["root"], split_cfg["file"], evidence), split_cfg["sha256"],
                               split_cfg["counts"])
    shard_files = [f for shard in sources.cell_files(cell, evidence).values() for f in shard.values()]
    settings = {**cfg, "check": {"model": model, "k": k}, "pinned_inputs": [
        {"root": split_cfg["root"], "file": split_cfg["file"], "sha256": split_cfg["sha256"]},
        *({"root": views["root"], "file": f"{views['dir']}/{name}/{file}", "sha256": pin["sha256"]}
          for file, pin in views["cells"][name].items()),
        *({"root": root, "file": relative, "sha256": sha} for root, relative, _, sha in shard_files)]}
    run_dir = new_run_dir(STUDY, model, f"{tag}-k{k}")
    check_settings(run_dir, settings)
    inputs = [file_entry(sources.CONFIG_DIR / cfg[key]["file"]) for key in ("sources_csv", "evidence_csv")]
    write_run_card(run_dir, status=STARTED, settings=settings, experiment=file_entry(sources.CONFIG_FILE),
                   inputs=inputs, upstream_runs=[])
    log = contract.FilterLog()
    items, pairs = read_view(folder, views["cells"][name], split, a_schema, log)
    votes, audit_rows = vote_tables(cell, evidence, split, cfg, log)
    out = compare(items, pairs, votes, cfg, int(views["chunk_items"]))
    out["summary"]["vote_tables_of_papers_not_in_the_view"] = len(set(votes) - set(items))
    _write_csv(run_dir / "summary.csv", [{"measure": m, "value": v} for m, v in out["summary"].items()])
    _write_csv(run_dir / "ledger.csv", out["ledger"])
    _write_csv(run_dir / "with_without.csv", out["with_without"])
    _write_csv(run_dir / "b_audit.csv", audit_rows)
    _write_csv(run_dir / "filters.csv", log.rows)
    stages = sorted({r["stage"] for r in out["ledger"]})
    columns = {st: {"columns": sum(1 for r in out["ledger"] if r["stage"] == st),
                    "with_a_value": sum(1 for r in out["ledger"] if r["stage"] == st and r["computed"]),
                    "missing_cells": sum(r["n_missing"] or 0 for r in out["ledger"] if r["stage"] == st)}
               for st in stages}
    card = write_run_card(run_dir, written={"items": out["summary"]["items"], "pairs": out["summary"]["pairs"]},
                          headline={"summary": out["summary"], "columns": columns,
                                    "b_audit": {r["measure"]: r["value"] for r in audit_rows}})
    lines = [f"# {card['run_id']}", "", f"selector_v3b: the CPU check of B2 on the real pairs of {model} K{k}: A's "
             "exported view joined with the complete B run of the same cell. Nothing was fitted, no file of true "
             "authors was opened, no test paper was read; the files hold counts only.", "",
             f"- items {out['summary']['items']}, pairs {out['summary']['pairs']}, anomalies "
             f"{out['summary']['anomalies']}", f"- code commit: {card.get('git_commit')}", "", "## Files", "",
             "| File | Holds |", "|---|---|", *(f"| `{f}` | {what} |" for f, what in FILES.items()), ""]
    write_text_atomic(run_dir / "README.md", "\n".join(lines))
    write_run_card(run_dir, status=COMPLETE)
    return run_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="a model of a complete Paper B cell")
    parser.add_argument("--k", required=True, type=int, help="the cell's K")
    parser.add_argument("--tag", default="b2-real-v1", help="the run's tag (the K is appended)")
    args = parser.parse_args(argv)
    print(run(args.model, args.k, args.tag))


if __name__ == "__main__":
    main()
