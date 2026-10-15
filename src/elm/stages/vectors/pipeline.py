"""Step 2 (vectors): the steering vectors of ONE method from the build papers of a split (plan v3, step 4).

1. Per build paper (the targets of the build part), its false lists (negatives.py: drawn from a pool of
   build-part papers, topped up from the build + tune papers when that pool runs dry, the default; or
   taken from its team item) -> build_false_lists.jsonl, and the leakage share of the build texts over
   the tune and test papers.
2. Per build paper, the method's difference (methods/, collected by diffs.py) -> diffs_<method>.pt
   (bf16, resumable); per tune paper (targets and a sample of controls), its contrast states on the
   measure items' lists -> states_tune.pt.
3. The aggregations mean, wmean (weights from the label run's margins), median, pca (methods/aggregation.py)
   -> vectors_<aggregation>.pt, and n_shuffled label-shuffled controls -> vectors_shuffled<k>.pt; every
   vector at unit length with its natural norm per layer in manifest.csv.
4. typical_norm.csv (norms.py): the typical hidden-state norm per layer, the unit of the steer stage's alpha.
5. checks.csv (checks.py): split-half stability, separation rates, cosines (between aggregations, between
   methods, and between the mean of the 4 highest bins' build papers and the mean of all); run.json, README.md.

Output: data/runs/vectors/<group>/<date>_<model>_<tag>/ (group = caa for c1, open_answer for c2).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import load_config, model_spec
from ...common.files import sha256_file, spaced_indexes, write_jsonl
from ..label.results import CONTROL, STRONG, TARGET, load_labels
from ..prepare.results import load_mc_team
from ..split.results import BUILD, TEST, TUNE, require_split, split_file
from .checks import N_TOP_BINS, run_checks
from .diffs import DIFF, NEG, POS, collect_diffs, collect_states, diffs_file
from .methods import method_module, run_group
from .methods.aggregation import aggregate, shuffled_vectors
from .negatives import (DEFAULT_NEGATIVES, MEASURE_ITEMS, N_FALSE, NEGATIVES, build_records, items_from_records,
                        leakage_share, lists_per_paper, n_from_dev_pool)
from .norms import typical_norm_table
from .report import finish, write_manifest, write_table
from .results import (BUILD_FALSE_LISTS_FILE, CHECKS_FILE, REAL, SHUFFLED, SHUFFLED_AGGREGATION, STAGE, TYPICAL_NORM_FILE,
                      load_vectors, manifest_rows, save_vector)


def select_papers(split_df: pd.DataFrame, part: str, groups, limit: int | None = None,
                  papers: list[dict] | None = None) -> list[dict]:
    """The papers of one part and some groups of a split from a label run, as dicts with ``part`` and
    ``group``, in split order; with ``limit``, that many per group evenly spaced through the group.
    ``papers``: the candidate papers (loaded when not given)."""
    rows = split_df[(split_df["part"] == part) & (split_df["group"].isin(list(groups)))]
    chosen: dict[str, dict] = {}
    for group, g in rows.groupby("group", sort=False):
        ids = g["paper_id"].tolist()
        for i in spaced_indexes(len(ids), limit):
            chosen[ids[i]] = {"part": part, "group": group}
    return [{**p, **chosen[p["paper_id"]]} for p in (papers or load_candidate_papers()) if p["paper_id"] in chosen]


def label_info(label_run: str | Path, paper_ids: list[str]) -> tuple[list[float], list[bool]]:
    """Per build paper (in order): its unsteered ``margin_all`` (NaN when missing) and whether its
    multiple-choice outcome is strong."""
    df = load_labels(label_run).set_index("paper_id")
    margins = [float(df["margin_all"].get(pid, float("nan"))) if pid in df.index else float("nan") for pid in paper_ids]
    strong = [bool(pid in df.index and df["mc_team_outcome"].get(pid) == STRONG) for pid in paper_ids]
    return margins, strong


def run_vectors(method: str, model: str | None = None, tag: str | None = None, run_dir: str | None = None,
                split_tag: str = "v2", label_run: str | None = None, limit: int | None = None,
                experiment: str | None = None, compare_runs: list[str] | None = None, grid: dict | None = None) -> Path:
    """The entry point of scripts/vectors/build.py. ``method``: c1 or c2 (one per run); ``model``: a
    models.yaml name; ``label_run``: default the split's label run; ``compare_runs``: other vectors runs
    whose vectors are compared with this run's (cosines between methods); ``grid``: this run's values
    for base.yaml -> vectors (aggregations, n_shuffled, negatives, ...). The upstream runs are checked first."""
    from ...llm.loading import model_identity
    from ...llm.loading import load_model

    cfg = load_config()
    vcfg = {**cfg["vectors"], **(grid or {})}
    negatives = str(vcfg.get("negatives", DEFAULT_NEGATIVES))
    if negatives not in NEGATIVES:
        raise ValueError(f"vectors.negatives must be one of {NEGATIVES}, got {negatives!r}")
    module = method_module(method)
    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    if "part" not in split_df.columns:
        raise runs.UpstreamError(f"split {split_tag!r} is not a split from a label run (no part column); plan v3 needs one")
    label_run = label_run or card.get("label_run") or card["source_run"]
    label_dir = upstream.check_upstream(label_run, spec["name"], smoke)
    others = [(ref, load_vectors(upstream.check_upstream(ref, spec["name"], smoke))) for ref in (compare_runs or [])]
    items = load_mc_team()
    if not items:
        raise runs.UpstreamError("data/prepared/mc_team.jsonl is empty: build the team items first (scripts/prepare/build_team_items.py)")

    papers = load_candidate_papers()
    groups = sorted(split_df["group"].unique())
    build = select_papers(split_df, BUILD, [TARGET], limit, papers)
    tune = (select_papers(split_df, TUNE, [TARGET], limit, papers)
            + select_papers(split_df, TUNE, [CONTROL], limit or vcfg["n_states_controls"], papers))
    pool = select_papers(split_df, BUILD, groups, papers=papers)                 # every build-part paper: the first sources
    tune_all = select_papers(split_df, TUNE, groups, papers=papers)
    dev = pool + tune_all                                                        # the fallback pool: build + tune, never test
    held_out = tune_all + select_papers(split_df, TEST, groups, papers=papers)
    records = build_records(negatives, build, pool, items, cfg["prepare"]["bins"], int(cfg["seed"]), dev_papers=dev)
    build_items = items_from_records(records, build)
    leakage = leakage_share(build_items, held_out)
    per_paper, n_dev = lists_per_paper(records), n_from_dev_pool(records)
    typical_papers = [build[i] for i in spaced_indexes(len(build), limit or vcfg["n_typical_papers"])]
    origin = ("their team items" if negatives == MEASURE_ITEMS
              else f"a pool of {len(pool)} build papers, then {len(dev)} build + tune papers")
    print(f"[vectors] method {method}: {len(build)} build targets ({len(build_items)} with false lists from {origin}); "
          f"lists per build paper: {', '.join(f'{k}: {v}' for k, v in per_paper.items())} ({n_dev} from the dev pool); "
          f"{len(tune)} tune papers for states, {len(typical_papers)} papers for the typical norm; "
          f"leakage share of the build texts over {len(held_out)} tune + test papers: {leakage:.3f}")

    hf_id = spec["hf_id"]
    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit), method=run_group(method))
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"step": STAGE, "model": hf_id, **model_identity(m, tokenizer), "method": method, "split_tag": split_tag, "label_run": runs.run_ref(label_dir),
                "limit": limit, "split_sha256": sha256_file(split_file(split_tag)), "aggregations": list(vcfg["aggregations"]),
                "n_shuffled": int(vcfg["n_shuffled"]), "wmean_taus": list(vcfg["wmean_taus"]), "position": module.POSITION,
                "negatives": negatives, "seed": int(cfg["seed"])}
    runs.check_settings(run_dir, settings)
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings, status="started",
                            upstream_runs=[runs.run_ref(label_dir), *(compare_runs or [])], split_name=split_tag,
                            **runs.experiment_entry(experiment))
    write_jsonl(run_dir / BUILD_FALSE_LISTS_FILE, records)

    diffs = collect_diffs(m, tokenizer, build, method, build_items, run_dir)
    states = collect_states(m, tokenizer, tune, method, items, run_dir)
    if not diffs["paper_ids"]:
        raise runs.UpstreamError(f"no build paper has false lists: no vector can be built ({len(build)} build papers)")
    margins, strong = label_info(label_dir, diffs["paper_ids"])

    rows, wmean_info = [], None
    aggs = aggregate(diffs[DIFF], which=vcfg["aggregations"], margins=margins, taus=vcfg["wmean_taus"])
    for agg, a in aggs.items():
        meta = {k: v for k, v in a.items() if k not in ("vector", "natural_norm")}
        if agg == "wmean":
            wmean_info = meta
        f = save_vector(run_dir, a["vector"], a["natural_norm"], method, REAL, agg, 0, len(diffs["paper_ids"]), **meta)
        rows += manifest_rows(f.name, method, REAL, agg, 0, len(diffs["paper_ids"]), a["natural_norm"])
    for seed, s in shuffled_vectors(diffs[DIFF], range(1, int(vcfg["n_shuffled"]) + 1)).items():
        f = save_vector(run_dir, s["vector"], s["natural_norm"], method, SHUFFLED, SHUFFLED_AGGREGATION, seed,
                        len(diffs["paper_ids"]), signs=s["signs"].tolist())
        rows += manifest_rows(f.name, method, SHUFFLED, SHUFFLED_AGGREGATION, seed, len(diffs["paper_ids"]), s["natural_norm"])
    manifest = write_manifest(run_dir, rows)

    typical = typical_norm_table(m, tokenizer, typical_papers, int(cfg["model"]["max_new_tokens"]))
    write_table(run_dir, TYPICAL_NORM_FILE, typical)
    state_data = {"paper_ids": states["paper_ids"], "groups": states["groups"], POS: states[POS], NEG: states[NEG]}
    bin_of = {p["paper_id"]: p["citation_bin"] for p in build}
    checks = run_checks(method, diffs[DIFF], margins, strong, state_data, load_vectors(run_dir), int(vcfg["split_half_repeats"]),
                        int(cfg["seed"]), aggregations=list(vcfg["aggregations"]), others=others,
                        bins=[bin_of.get(pid) for pid in diffs["paper_ids"]], top_bins=list(cfg["prepare"]["bins"])[-N_TOP_BINS:])
    write_table(run_dir, CHECKS_FILE, checks)
    finish(run_dir, method, manifest, typical, checks, diffs_file(run_dir, method).name, len(build), len(states["paper_ids"]),
           len(diffs["skipped"]), int(diffs["n_fallback"]) + int(states["n_fallback"]), wmean_info,
           negatives=negatives, leakage=leakage, n_held_out=len(held_out),
           n_short_lists=sum(1 for r in records if 0 < len(r["lists"]) < N_FALSE),
           n_papers=len(diffs["paper_ids"]), n_pool_fallback=n_dev, lists_per_paper=per_paper)
    print(f"done -> {run_dir}\nvectors: {sorted(manifest['file'].unique())}")
    return run_dir
