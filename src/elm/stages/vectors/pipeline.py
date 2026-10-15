"""Step 2 (vectors): the steering vectors of ONE method from the build papers of a split (plan v3, step 4).

0. Before the model is loaded (a refused run costs no model load): the experiment file's keys and base.yaml's
   vectors section (common/config.check_keys: a misspelt key is refused, never replaced by a default); the
   split (from a label run); the label run, which must be the split's own (``label_run`` names it only to
   be checked); the compared vectors runs, which must come from the same split (data.md: upstream runs
   agree with each other); the team items; the false lists of the build texts; the run folder (finished,
   other settings, other code, another process writing it: common/runs.check_settings).
1. Per build paper (the targets of the build part: by default every one, or with ``papers.group_column:
   group_tight`` only those that are targets under the tightened rule in the split's own label run (its column
   ``group_tight``: a subset, a = 4 and p_true >= 0.5 within a >= 3, so no paper changes part), and with
   ``papers.bins`` only those citation bins -- the vector sources of the steering pilot, user 2026-10-15; the pool
   of false lists stays the whole build part so every false list keeps its bin match), its false lists (negatives.py: drawn from a pool of
   build-part papers, topped up from the build + tune papers when that pool runs dry, the default; or
   taken from its team item) -> build_false_lists.jsonl, the leakage share of the build texts over the
   tune and test papers, and how many citation bins each false list lies from its paper's own bin.
2. Per build paper, the method's difference (methods/, collected by diffs.py) -> diffs_<method>.pt
   (bf16, resumable); per tune paper (targets and a sample of controls), its contrast states on the
   measure items' lists -> states_tune.pt.
3. The aggregations mean, wmean (weights from the label run's margins), median, pca (aggregation.py)
   -> vectors_<aggregation>.pt, and n_shuffled label-shuffled controls, each with the component along
   the real mean vector removed -> vectors_shuffled<k>.pt; every vector at unit length with its natural
   norm per layer in manifest.csv.
4. typical_norm.csv (norms.py): the typical hidden-state norm per layer, the unit of the steer stage's alpha.
5. checks.csv (checks.py): split-half stability, separation rates, cosines (between aggregations, between
   methods, across layers, the shuffled controls against the real vector before and after the removal,
   and between the mean of the highest bins' build papers and the mean of all); run.json, README.md.

Output: data/runs/vectors/<group>/<date>_<model>_<tag>/ (group = caa for c1, open_answer for c2).
"""

from __future__ import annotations

from pathlib import Path

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, check_experiment as check_experiment_file, check_keys, load_config, model_spec
from ...common.files import sha256_file, spaced_indexes, write_jsonl
from ..label.results import CONTROL, GROUP_COLUMN, GROUP_COLUMNS, STRONG, TARGET, load_labels
from ..prepare.results import load_mc_team
from ..split.results import ALL_BINS, BUILD, TEST, TUNE, papers_of, require_split, split_file
from .aggregation import aggregate, mean_vector, shuffled_vectors
from .checks import run_checks
from .diffs import DIFF, NEG, POS, collect_diffs, collect_states, diffs_file
from .methods import method_module, run_group
from .negatives import (MEASURE_ITEMS, N_FALSE, NEGATIVES, bin_distance_summary, bin_distances, build_records,
                        items_from_records, leakage_share, lists_per_paper, n_from_dev_pool)
from .norms import typical_norm_table
from .report import finish, write_manifest, write_table
from .results import (BUILD_FALSE_LISTS_FILE, CHECKS_FILE, REAL, SHUFFLED, SHUFFLED_AGGREGATION, STAGE, TYPICAL_NORM_FILE,
                      bins_label, load_vectors, manifest_rows, save_vector)

# The keys a vectors experiment file may hold (common/config.check_keys; load_experiment checks only the global list).
TOP_KEYS = ("description", "stage", "model", "tag", "split", "label_run", "vectors_runs", "papers", "grid")
# papers: limit (a smoke test), bins (all, or a list of prepare.bins: the build targets of those bins only) and
# group_column (group = the split's build targets, the default; group_tight = those that are targets under the label
# run's tightened rule too).
PAPERS_KEYS = ("limit", "bins", "group_column")
# base.yaml -> vectors: every setting of a vectors run; an experiment's ``grid`` may override any of them, nothing else.
VECTOR_KEYS = ("method", "negatives", "aggregations", "wmean_taus", "wmean_min_share", "n_shuffled", "n_typical_papers",
               "n_states_controls", "split_half_repeats", "n_top_bins", "norms_batch_size")


def check_experiment(experiment: str | Path | None) -> None:
    """The experiment file (if any) holds only keys this stage reads: TOP_KEYS at the top level, PAPERS_KEYS in
    ``papers`` and VECTOR_KEYS in ``grid`` (ConfigError names the unknown keys)."""
    check_experiment_file(experiment, STAGE, {None: TOP_KEYS, "papers": PAPERS_KEYS, "grid": VECTOR_KEYS})


def run_settings_of(grid: dict | None) -> dict:
    """base.yaml -> vectors with the experiment's ``grid`` on top, both checked (VECTOR_KEYS)."""
    base = check_keys(load_config()["vectors"], VECTOR_KEYS, "config/base.yaml vectors")
    vcfg = {**base, **check_keys(grid, VECTOR_KEYS, "grid of the vectors experiment")}
    if vcfg["negatives"] not in NEGATIVES:
        raise ConfigError(f"vectors.negatives must be one of {NEGATIVES}, got {vcfg['negatives']!r}")
    return vcfg


def build_selection(papers: dict | None, all_bins: list[str]) -> tuple[str, list[str] | None]:
    """Which build targets a run builds from (the experiment's ``papers`` section, PAPERS_KEYS): the label column
    (``group_column``: ``group`` = every build target of the split, the default; ``group_tight`` = those that are
    targets under the tightened rule in the split's label run, ``tight_targets``) and the citation bins (``bins``:
    "all" = None, or a list in the order of ``all_bins``, base.yaml prepare.bins; an unknown or repeated bin and an
    empty list are refused, ConfigError). Example: ``{"bins": ["3-4", "0-2"], "group_column": "group_tight"}`` ->
    ``("group_tight", ["0-2", "3-4"])``."""
    pcfg = check_keys(papers, PAPERS_KEYS, "papers of the vectors experiment")
    group_column = pcfg.get("group_column") or GROUP_COLUMN
    if group_column not in GROUP_COLUMNS:
        raise ConfigError(f"papers.group_column must be one of {GROUP_COLUMNS}, got {group_column!r}")
    bins = pcfg.get("bins", ALL_BINS)
    if bins is None or (isinstance(bins, str) and bins.lower() == ALL_BINS):
        return group_column, None
    if isinstance(bins, str) or not bins:
        raise ConfigError(f"papers.bins must be 'all' or a non-empty list of citation bins, got {bins!r}")
    unknown = [b for b in bins if b not in all_bins]
    if unknown or len(set(bins)) != len(bins):
        raise ConfigError(f"papers.bins holds unknown or repeated bins {unknown or list(bins)}; config/base.yaml prepare.bins "
                          f"are {all_bins}")
    return group_column, [b for b in all_bins if b in bins]


def tight_targets(label_run: str | Path, group_column: str) -> set[str] | None:
    """The paper ids allowed as build targets under ``group_column``: None for ``group`` (every build target of the
    split), else the papers whose value in that column of the label run (the split's own) is ``target``; a label run
    without the column is refused (UpstreamError)."""
    if group_column == GROUP_COLUMN:
        return None
    df = load_labels(label_run)
    if group_column not in df.columns:
        raise runs.UpstreamError(f"label run {runs.run_ref(label_run)} has no column {group_column!r} (its columns: "
                                 f"{list(df.columns)}): papers.group_column must be one of {GROUP_COLUMNS}")
    return set(df.loc[df[group_column] == TARGET, "paper_id"])


def same_run(a: str | Path, b: str | Path) -> bool:
    """True when two references (``label/<id>``, a folder) name the same run folder."""
    return runs.run_ref(runs.resolve_run(a)) == runs.run_ref(runs.resolve_run(b))


def label_info(label_run: str | Path, paper_ids: list[str]) -> tuple[list[float], list[bool]]:
    """Per build paper (in order): its unsteered ``margin_all`` (NaN when missing) and whether its
    multiple-choice outcome is strong."""
    df = load_labels(label_run).set_index("paper_id")
    margins = [float(df["margin_all"].get(pid, float("nan"))) if pid in df.index else float("nan") for pid in paper_ids]
    strong = [bool(pid in df.index and df["mc_team_outcome"].get(pid) == STRONG) for pid in paper_ids]
    return margins, strong


def run_vectors(method: str | None = None, model: str | None = None, tag: str | None = None, run_dir: str | None = None,
                split_tag: str = "v2", label_run: str | None = None, limit: int | None = None,
                experiment: str | None = None, compare_runs: list[str] | None = None, grid: dict | None = None,
                papers: dict | None = None) -> Path:
    """The entry point of scripts/vectors/build.py. ``method``: c1 or c2 (one per run; default the grid's,
    else base.yaml vectors.method); ``model``: a models.yaml name; ``label_run``: must be the split's label
    run (the default); ``compare_runs``: other vectors runs of the same split whose vectors are compared with
    this run's (cosines between methods); ``grid``: the experiment's grid, this run's values for base.yaml ->
    vectors; ``papers``: the experiment's papers section without its limit (``bins``, ``group_column``: which
    build targets, build_selection). Everything that needs no model is checked before the model is loaded."""
    from ...llm.loading import IDENTITY_KEYS, load_model, model_identity

    check_experiment(experiment)
    cfg = load_config()
    vcfg = run_settings_of(grid)
    method = method or vcfg["method"]
    module = method_module(method)
    negatives = vcfg["negatives"]
    bins = list(cfg["prepare"]["bins"])
    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    group_column, paper_bins = build_selection({k: v for k, v in (papers or {}).items() if k != "limit"}, bins)
    split_sha = sha256_file(split_file(split_tag))
    split_label = card.get("label_run") or card["source_run"]
    if label_run and not same_run(label_run, split_label):
        raise runs.UpstreamError(f"label run {label_run} is not the label run of split {split_tag!r} ({split_label}): the "
                                 "margins and the strong subset would describe other papers than the split's groups (data.md)")
    label_dir = upstream.check_upstream(split_label, spec["name"], smoke)
    allowed = tight_targets(label_dir, group_column)          # None = every build target; else the tightened rule's
    others = []
    for ref in compare_runs or []:
        other_dir = upstream.check_upstream(ref, spec["name"], smoke)
        if upstream.split_sha256_of(other_dir) != split_sha:
            raise runs.UpstreamError(f"vectors run {ref} was built from another split than {split_tag!r} (split_sha256 differs): "
                                     "its vectors cannot be compared with this run's")
        others.append((ref, load_vectors(other_dir)))
    items = load_mc_team()
    if not items:
        raise runs.UpstreamError("data/prepared/mc_team.jsonl is empty: build the team items first (scripts/prepare/build_team_items.py)")

    papers = load_candidate_papers()
    groups = sorted(split_df["group"].unique())
    build = papers_of(split_df, [BUILD], [TARGET], limit, papers, bins=paper_bins, only=allowed)
    if not build:
        raise runs.UpstreamError(f"no build target under column {group_column!r} in bins {bins_label(paper_bins)} of split "
                                 f"{split_tag!r}: nothing to build a vector from")
    tune = (papers_of(split_df, [TUNE], [TARGET], limit, papers)
            + papers_of(split_df, [TUNE], {CONTROL: int(vcfg["n_states_controls"])}, limit, papers))
    pool = papers_of(split_df, [BUILD], groups, papers=papers)      # every build-part paper, every bin: the first sources
    tune_all = papers_of(split_df, [TUNE], groups, papers=papers)
    dev = pool + tune_all                                                        # the fallback pool: build + tune, never test
    held_out = tune_all + papers_of(split_df, [TEST], groups, papers=papers)
    records = build_records(negatives, build, pool, items, bins, int(cfg["seed"]), dev_papers=dev)
    build_items = items_from_records(records, build)
    leakage = leakage_share(build_items, held_out)
    per_paper, n_dev = lists_per_paper(records), n_from_dev_pool(records)
    distance = bin_distance_summary(bin_distances(records, papers, bins))
    typical_papers = [build[i] for i in spaced_indexes(len(build), limit or int(vcfg["n_typical_papers"]))]
    origin = ("their team items" if negatives == MEASURE_ITEMS
              else f"a pool of {len(pool)} build papers, then {len(dev)} build + tune papers")
    print(f"[vectors] method {method}: {len(build)} build targets (column {group_column}, bins {bins_label(paper_bins)}; "
          f"{len(build_items)} with false lists from {origin}); "
          f"lists per build paper: {', '.join(f'{k}: {v}' for k, v in per_paper.items())} ({n_dev} from the dev pool); "
          f"false lists per bin distance from their paper's bin: {distance['counts']}; "
          f"{len(tune)} tune papers for states, {len(typical_papers)} papers for the typical norm; "
          f"leakage share of the build texts over {len(held_out)} tune + test papers: {leakage:.3f}")

    hf_id = spec["hf_id"]
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit), method=run_group(method))
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"step": STAGE, "model": hf_id, "method": method, "split_tag": split_tag, "label_run": runs.run_ref(label_dir),
                "limit": limit, "group_column": group_column, "bins": ALL_BINS if paper_bins is None else list(paper_bins),
                "split_sha256": split_sha, "position": module.POSITION, "seed": int(cfg["seed"]),
                **{k: vcfg[k] for k in VECTOR_KEYS if k != "method"}}
    identity_keys = IDENTITY_KEYS                          # the settings only the loaded model can give
    runs.check_settings(run_dir, settings, ignore=identity_keys)

    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    settings = {**settings, **model_identity(m, tokenizer)}
    runs.check_settings(run_dir, settings)
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings, status=runs.STARTED,
                            upstream_runs=[runs.run_ref(label_dir), *(compare_runs or [])], split_name=split_tag,
                            **runs.experiment_entry(experiment))
    write_jsonl(run_dir / BUILD_FALSE_LISTS_FILE, records)

    diffs = collect_diffs(m, tokenizer, build, method, build_items, run_dir)
    states = collect_states(m, tokenizer, tune, method, items, run_dir)
    if not diffs["paper_ids"]:
        raise runs.UpstreamError(f"no build paper has false lists: no vector can be built ({len(build)} build papers)")
    margins, strong = label_info(label_dir, diffs["paper_ids"])

    rows, wmean_info, n_papers, bins_lbl = [], None, len(diffs["paper_ids"]), bins_label(paper_bins)
    wmean_rule = {"taus": list(vcfg["wmean_taus"]), "min_share": float(vcfg["wmean_min_share"])}
    aggs = aggregate(diffs[DIFF], which=vcfg["aggregations"], margins=margins, **wmean_rule)
    for agg, a in aggs.items():
        meta = {k: v for k, v in a.items() if k not in ("vector", "natural_norm")}
        if agg == "wmean":
            wmean_info = meta
        f = save_vector(run_dir, a["vector"], a["natural_norm"], method, REAL, agg, 0, n_papers, **meta)
        rows += manifest_rows(f.name, method, REAL, agg, 0, n_papers, a["natural_norm"], group_column, paper_bins)
    seeds = range(1, int(vcfg["n_shuffled"]) + 1)
    for seed, s in shuffled_vectors(diffs[DIFF], seeds, mean_vector(diffs[DIFF])).items():
        f = save_vector(run_dir, s["vector"], s["natural_norm"], method, SHUFFLED, SHUFFLED_AGGREGATION, seed, n_papers,
                        signs=s["signs"].tolist())
        rows += manifest_rows(f.name, method, SHUFFLED, SHUFFLED_AGGREGATION, seed, n_papers, s["natural_norm"], group_column, paper_bins)
    manifest = write_manifest(run_dir, rows)

    typical = typical_norm_table(m, tokenizer, typical_papers, int(cfg["model"]["max_new_tokens"]), int(vcfg["norms_batch_size"]))
    write_table(run_dir, TYPICAL_NORM_FILE, typical)
    state_data = {"paper_ids": states["paper_ids"], "groups": states["groups"], POS: states[POS], NEG: states[NEG]}
    bin_of = {p["paper_id"]: p["citation_bin"] for p in build}
    checks = run_checks(method, diffs[DIFF], margins, strong, state_data, load_vectors(run_dir), int(vcfg["split_half_repeats"]),
                        int(cfg["seed"]), aggregations=list(vcfg["aggregations"]), others=others,
                        bins=[bin_of.get(pid) for pid in diffs["paper_ids"]],
                        top_bins=bins[max(0, len(bins) - int(vcfg["n_top_bins"])):], **wmean_rule)
    write_table(run_dir, CHECKS_FILE, checks)
    finish(run_dir, method, manifest, typical, checks, diffs_file(run_dir, method).name, len(build), len(states["paper_ids"]),
           len(diffs["skipped"]), int(diffs["n_fallback"]) + int(states["n_fallback"]), wmean_info,
           negatives=negatives, leakage=leakage, n_held_out=len(held_out),
           n_short_lists=sum(1 for r in records if 0 < len(r["lists"]) < N_FALSE),
           n_papers=n_papers, n_pool_fallback=n_dev, lists_per_paper=per_paper, bin_distance=distance,
           group_column=group_column, bins=bins_lbl)
    print(f"done -> {run_dir}\nvectors: {sorted(manifest['file'].unique())}")
    return run_dir
