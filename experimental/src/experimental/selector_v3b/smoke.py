"""The CPU check of the feature code on a small sample of real rows. It fits nothing, scores nothing against the true
authors, reads no test paper, and writes counts only: no name, no paper id, no raw row.

    python -m experimental.selector_v3b.smoke [--tag smoke]

It reads the first ``smoke.papers`` papers of one V2 input bundle (tune part) and of one shard of one complete Paper
B cell, both pinned by the file index, and writes a run (shared_core.common.runs) under data/runs/selector_v3b/:

    v2_parity.csv           the pinned V2 copy against the V2 source run on the same rows, per feature set
    ledger.csv              one row per column of the V2 reference (58), of B1 and of B3 on the same pairs
    field_availability.csv  per raw candidate field, how many candidates of the sample hold it
    b2_audit.csv            the B windows of the sample: statuses, exposures, candidate states (counts)
    filters.csv             every filter with its counts and its reason

The B sample has no item view yet (the V2 bundles hold no llama-3.3-70b K8 pool; A's contract brings it), so B2 is
checked up to the audited vote table here, and its pair features on fixtures only.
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
from shared_core.common.files import write_text_atomic
from shared_core.common.runs import COMPLETE, STARTED, check_settings, file_entry, new_run_dir, write_run_card

from . import adapter, contract, signals, sources
from .reference import ledger, v2_reference, v2_source
from .rules import indicators
from .votes import cells, tables

EXPERIMENT, STUDY = "experimental", "selector_v3b"
FILES = {
    "v2_parity.csv": "the pinned copy of the V2 reference against the V2 source, per feature set: pairs and columns "
                     "compared, whether the pair lists and the names are identical, the cells that differ and the "
                     "largest absolute difference",
    "ledger.csv": "one row per column: stage (v2, b1, b3), group, present, computed, n_rows, n_missing, missing_rate, "
                  "n_zero_filled (cells where V2 wrote 0 for an unavailable signal), variance, constant, status "
                  "(fitted or dropped) and the reason",
    "field_availability.csv": "per raw candidate field: candidates in the sample, how many hold a value, the rate, "
                              "the state",
    "b2_audit.csv": "one row per count of the B sample (measure, value): papers, windows, each window status, "
                    "repeated and unmatched fields, short and empty pools, candidates by state, mean vote rate",
    "filters.csv": "every filter: step, reason, rows in, rows out, rows dropped",
}


def feature_tables(items: list[dict], cfg: dict) -> dict:
    """The ledger of the V2 reference, B1 and B3 over the items' V2 pairs (the same rows for all three), their
    manifests, and the raw fields' availability. B3 runs without B rates here: its B columns are unavailable."""
    v2 = cfg["v2"]
    pairs = [v2_reference.pairs(i, v2["max_challengers"], v2["allow_equal_frequency"]) for i in items]
    xv, nv, keys = v2_reference.matrix(items, pairs, "freq_a_path_span")
    filled = v2_reference.zero_filled(items, pairs, "freq_a_path_span")
    xs, ns, keys_b1, used = signals.pair_matrix(items, pairs, cfg["b1"])
    if keys_b1 != keys:
        raise contract.ContractError("B1's rows are not the V2 reference's pairs")
    for key, start in zip(keys, used):
        ledger.check_prefix([start], key[contract.PAIR_KEY.index("k")])
    nr = list(indicators.names(cfg["b3"]))
    xr = np.vstack([indicators.pair_indicators(i, p, cfg["b3"], None)[0] for i, p in zip(items, pairs)]
                   or [np.zeros((0, len(nr)))])
    stages = {"v2": (xv, list(nv), v2_reference.GROUPS, filled, False),
              "b1": (xs, list(ns), signals.layout(cfg["b1"])[1], None, True),
              "b3": (xr, nr, indicators.groups(cfg["b3"]), None, True)}
    rows, manifests = [], {}
    if [contract.pair_key(p) for item_pairs in pairs for p in item_pairs] != keys:
        raise contract.ContractError("B3's rows are not the V2 reference's pairs")
    for stage, (x, names, groups, zero_filled, drop) in stages.items():
        report = ledger.column_report(x, names, requested=names, groups=groups, zero_filled=zero_filled)
        if stage == "b3":
            ledger.exclude(report, indicators.control_only(cfg["b3"]),
                           "historical control only: its threshold was tuned on the old split's labels")
        manifests[stage] = ledger.manifest(stage, report, drop=drop)
        for r in report:                        # the ledger says what the manifest says: a frozen column is kept
            if r["status"] == ledger.DROPPED and r["feature"] in manifests[stage]["fitted"]:
                r["status"], r["reason"] = ledger.FITTED, f"kept by the frozen reference: {r['reason']}"
        rows += [{"stage": stage, **{k: v for k, v in r.items() if k != "requested"}} for r in report]
    contract.check_feature_names([r["feature"] for r in rows])
    return {"n_items": len(items), "n_items_with_pairs": sum(1 for p in pairs if p), "n_pairs": len(keys),
            "ledger": rows, "manifests": manifests, "availability": signals.field_availability(items)}


def parity(bundle_rows: list[dict], items: list[dict], cfg: dict) -> list[dict]:
    """Per feature set: the pinned copy's pairs and matrix against the V2 source's for the same rows."""
    v2 = cfg["v2"]
    live = v2_source.run(bundle_rows)
    pairs = [v2_reference.pairs(i, v2["max_challengers"], v2["allow_equal_frequency"]) for i in items]
    mine = [[[p["item_id"], p["incumbent_slot"], p["old_candidate_id"], p["candidate_id"]] for p in ps] for ps in pairs]
    out = []
    for feature_set in v2["feature_sets"]:
        x, names, _ = v2_reference.matrix(items, pairs, feature_set)
        want = np.asarray(live["matrices"][feature_set]["X"], dtype=np.float64).reshape(-1, len(names))
        same_shape = want.shape == x.shape
        differ = int((x != want).sum()) if same_shape else None
        out.append({"feature_set": feature_set, "n_pairs": int(x.shape[0]), "n_columns": int(x.shape[1]),
                    "pairs_identical": mine == live["pairs"],
                    "names_identical": list(names) == live["matrices"][feature_set]["names"],
                    "n_cells_differing": differ,
                    "max_abs_difference": float(np.abs(x - want).max()) if same_shape and x.size else
                    (0.0 if same_shape else None)})
    return out


def _bundle_sample(cfg: dict, evidence: dict, split: dict, cells_: list[dict], log: contract.FilterLog):
    """The first papers of the settings' bundle as (bundle rows, items); test papers are skipped before conversion."""
    name, n = cfg["smoke"]["bundle"], cfg["smoke"]["papers"]
    model, k = name.rsplit("_k", 1)
    relative = cfg["v2"]["bundles"][name]
    file = sources.pinned("worktrees", relative, evidence)
    cell = sources.require_complete(cells_, "starts_choice", model, int(k), "A")
    view = {"task": "starts_choice", "model": model, "model_revision": "not-bound-in-the-v2-bundle",
            "pool_run": cell["pool"], "greedy_origin": "paper_input", "prompt_hashes": {"A": cell["prompt_sha256"]},
            "source_hashes": {"bundle": evidence[("worktrees", relative)][1]}}
    with gzip.open(file, "rt", encoding="utf-8") as fh:
        read = [json.loads(line) for line in itertools.islice(fh, n)]
    rows = [r for r in read if r["paper_id"] not in split["test_ids"] and r.get("part") != "test"]
    log.record("bundle", "test part of the split", len(read), len(rows))
    return rows, [adapter.item_from_v2_bundle(r, split, **view)[0] for r in rows]


def _b2_sample(cfg: dict, evidence: dict, split: dict, cells_: list[dict], log: contract.FilterLog) -> list[dict]:
    """The audit and the vote tables of the first papers of one shard of the settings' B cell, as counts."""
    want, n = cfg["smoke"]["b_cell"], cfg["smoke"]["papers"]
    cell = cells.require_paper_b_cell(want["model"], want["k"], cells_)
    shard = cells.read_cell_shard(cell, cfg["smoke"]["b_shard"], evidence, split)
    log.rows += shard["log"].rows
    counts: dict[str, float] = {"papers": 0, "windows": 0, "repeated_fields": 0, "unmatched_fields": 0,
                                "short_pools": 0, "empty_pools": 0, "candidates": 0}
    rates = []
    for pid in itertools.islice(shard["papers"], n):
        paper, rows = shard["papers"][pid], shard["windows"][pid]
        audit = tables.audit_windows(paper, rows, cfg["b2"], want["k"])
        counts["papers"] += 1
        counts["windows"] += audit["windows"]
        counts["repeated_fields"] += audit["repeated_fields"]
        counts["unmatched_fields"] += audit["unmatched_fields"]
        counts["short_pools"] += int(0 < audit["n"] < cfg["b2"]["group_size"])
        counts["empty_pools"] += int(audit["empty_pool"])
        for status, c in audit["statuses"].items():
            counts[f"status_{status}"] = counts.get(f"status_{status}", 0) + c
        for row in tables.vote_table(paper, rows, cfg["b2"], want["k"], model=want["model"]):
            counts["candidates"] += 1
            counts[f"candidates_{row['state']}"] = counts.get(f"candidates_{row['state']}", 0) + 1
            rates.append(row["b_rate"])
    counts["mean_vote_rate"] = float(np.mean(rates)) if rates else float("nan")
    return [{"measure": k, "value": v} for k, v in counts.items()]


def _write_csv(file: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(tag: str | None = None) -> Path:
    """Write the small-sample run and return its folder (module docstring)."""
    use_experiment(EXPERIMENT)
    cfg = sources.load_config()
    evidence, cells_ = sources.load_evidence(), sources.load_cells()
    split_cfg = cfg["split"]
    split = adapter.load_split(sources.pinned(split_cfg["root"], split_cfg["file"], evidence), split_cfg["sha256"],
                               split_cfg["counts"])
    settings = {k: v for k, v in cfg.items()}
    b_cell = cells.require_paper_b_cell(cfg["smoke"]["b_cell"]["model"], cfg["smoke"]["b_cell"]["k"], cells_)
    shard_files = sources.cell_files(b_cell, evidence)[cfg["smoke"]["b_shard"]].values()
    read = [("worktrees", split_cfg["file"]), ("worktrees", cfg["v2"]["bundles"][cfg["smoke"]["bundle"]]),
            *((root, relative) for root, relative, _, _ in shard_files)]
    settings["pinned_inputs"] = [{"root": root, "file": relative, "sha256": evidence[(root, relative)][1]}
                                 for root, relative in read]      # every source file the run reads, by root
    run_dir = new_run_dir(STUDY, cfg["smoke"]["model"], tag or cfg["smoke"]["tag"])
    check_settings(run_dir, settings)
    inputs = [file_entry(sources.CONFIG_DIR / cfg[k]["file"]) for k in ("sources_csv", "evidence_csv")]
    write_run_card(run_dir, status=STARTED, settings=settings, experiment=file_entry(sources.CONFIG_FILE),
                   inputs=inputs, upstream_runs=[])
    log = contract.FilterLog()
    bundle_rows, items = _bundle_sample(cfg, evidence, split, cells_, log)
    tables_ = feature_tables(items, cfg)
    usable, reason = v2_source.state()
    parity_rows = parity(bundle_rows, items, cfg) if usable else []
    b2_rows = _b2_sample(cfg, evidence, split, cells_, log)
    _write_csv(run_dir / "v2_parity.csv", parity_rows or [{"feature_set": None, "note": reason}])
    _write_csv(run_dir / "ledger.csv", tables_["ledger"])
    _write_csv(run_dir / "field_availability.csv", tables_["availability"])
    _write_csv(run_dir / "b2_audit.csv", b2_rows)
    _write_csv(run_dir / "filters.csv", log.rows)
    written = {"papers": tables_["n_items"], "papers_with_pairs": tables_["n_items_with_pairs"],
               "pairs": tables_["n_pairs"], "v2_source": reason,
               "manifests": {s: {k: m[k] for k in ("dimension", "names_sha256", "dropped")}
                             for s, m in tables_["manifests"].items()}}
    headline = {"v2_parity": parity_rows, "b2": {r["measure"]: r["value"] for r in b2_rows},
                "columns": {s: {"requested": len(m["requested"]), "fitted": m["dimension"]}
                            for s, m in tables_["manifests"].items()}}
    card = write_run_card(run_dir, written=written, headline=headline)
    lines = [f"# {card['run_id']}", "", "selector_v3b: the CPU check of the feature code on a small sample of real "
             "rows. Nothing was fitted, nothing was scored against the true authors, no test paper was read; the "
             "files hold counts only.", "", f"- sample: the first {cfg['smoke']['papers']} papers of the bundle "
             f"{cfg['smoke']['bundle']} and of shard {cfg['smoke']['b_shard']} of the B cell {cfg['smoke']['b_cell']}",
             f"- written: {json.dumps({k: v for k, v in written.items() if k != 'manifests'})}",
             f"- code commit: {card.get('git_commit')}", "", "## Files", "", "| File | Holds |", "|---|---|",
             *(f"| `{name}` | {what} |" for name, what in FILES.items()), ""]
    write_text_atomic(run_dir / "README.md", "\n".join(lines))
    write_run_card(run_dir, status=COMPLETE)
    return run_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default=None, help="the run's tag (default: the settings' smoke.tag)")
    print(run(parser.parse_args(argv).tag))


if __name__ == "__main__":
    main()
