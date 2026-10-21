"""Step 2 (vectors): the steering vectors of ONE method from the build papers of a split (plan v3, step 4).

0. Before the model is loaded (a refused run costs no model load): the experiment file's keys and base.yaml's
   vectors section (common/config.check_keys: a misspelt key is refused, never replaced by a default); the
   split (from a label run); the label run, which must be the split's own (``label_run`` names it only to
   be checked); the compared vectors runs, which must come from the same split (data.md: upstream runs
   agree with each other); the team items; the false lists of the build texts; the run folder (finished,
   other settings, other code, another process writing it: common/runs.check_settings).
1. Per build paper (the build papers of ``papers.groups``, known only by default; with ``papers.group_column:
   group_tight`` only the known ones that are known under the tightened rule too, and with ``papers.bins`` only
   those citation bins: selection.py; the pool of false lists stays the whole build part so every false list
   keeps its bin match), its false lists (negatives.py: drawn from a pool of
   build-part papers, topped up from the build + tune papers when that pool runs dry, the default; or
   taken from its team item) -> build_false_lists.jsonl, the leakage share of the build texts over the
   tune and test papers, and how many citation bins each false list lies from its paper's own bin.
2. Per build paper, the method's difference (methods/, collected by diffs.py) -> diffs_<method>.pt
   (bf16, resumable); per tune paper (every known one and a sample of unknown ones), its contrast states on the
   measure items' lists -> states_tune.pt (only when ``checks`` is on: they serve the separation check). With
   ``diffs_run`` the differences, false lists, typical norm and model identity are another vectors run's
   (reuse.py: the GPU pass done once) and no model is loaded.
3. The aggregations mean, wmean (weights from the label run's margins), median, pca (aggregation.py)
   -> vectors_<aggregation>.pt, and n_shuffled label-shuffled controls, each with the component along
   the real mean vector removed -> vectors_shuffled<k>.pt; every vector at unit length with its natural
   norm per layer in manifest.csv.
4. typical_norm.csv (norms.py): the typical hidden-state norm per layer, the unit of the steer stage's alpha.
5. checks.csv (checks.py; skipped with ``checks: false``, docs/experiment_design.md step 4): split-half stability,
   separation rates, cosines (between aggregations, between methods, across layers, the shuffled controls against the
   real vector before and after the removal, and between the mean of the highest bins' build papers and the mean of
   all); run.json, README.md.
Steps 2 and 4 need the model; 3 and 5 are CPU work (assemble.py) that runs after the model is released, or in
a CPU job of its own (``no_checks`` in the GPU job, then ``checks_only``: submit.sh --checks-job). A re-run
loads the model only for what its files lack (``model_work``).

Output: data/runs/vectors/<group>/<date>_<model>_<tag>/ (group = caa for c1, open_answer for c2).
"""

from __future__ import annotations

from pathlib import Path

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, check_experiment as check_experiment_file, check_keys, load_config, model_spec
from ...common.files import sha256_file, spaced_indexes, write_jsonl
from ..label.results import (KNOWN, STRONG, UNKNOWN, load_labels, old_column_names, with_new_group_keys,
                             with_new_group_settings)
from ..prepare.results import load_mc_team
from ..split.results import ALL_BINS, BUILD, TEST, TUNE, papers_of, require_split, split_file
from . import reuse
from .assemble import assemble, vectors_of
from .diffs import collect_diffs, collect_states, diffs_file, load_collected, no_states, pending, states_file
from .methods import method_module, run_group
from .negatives import (MEASURE_ITEMS, N_FALSE, NEGATIVES, bin_distance_summary, bin_distances, build_records,
                        items_from_records, leakage_share, lists_per_paper, n_from_dev_pool)
from .norms import typical_norm_table
from .report import write_table
from .results import BUILD_FALSE_LISTS_FILE, STAGE, TYPICAL_NORM_FILE, bins_label, load_typical_norm, load_vectors
from .selection import DEFAULT_GROUPS, PAPERS_KEYS, build_groups, build_papers, build_selection, tight_known

# The keys a vectors experiment file may hold (common/config.check_keys; load_experiment checks only the global list).
TOP_KEYS = ("description", "stage", "model", "tag", "split", "label_run", "vectors_runs", "diffs_run", "papers", "grid")
# papers: PAPERS_KEYS of selection.py (limit, bins, group_column, groups).
# base.yaml -> vectors: every setting of a vectors run; an experiment's ``grid`` may override any of them, nothing else.
# A grid written before 2026-10-18 may name n_states_unknown by its old name n_states_controls (label/results.
# old_column_names): it is read as today's name, so the experiment files of finished runs still load.
VECTOR_KEYS = ("method", "negatives", "aggregations", "wmean_taus", "wmean_min_share", "n_shuffled", "n_typical_papers",
               "n_states_unknown", "split_half_repeats", "n_top_bins", "norms_batch_size", "checks")
# What a run made before these settings existed (2026-10-18) did: its stored settings are read with these values, so
# such a run continued today is compared on what it did, not refused for a key it could not record.
BEFORE_GROUPS_AND_CHECKS = {"groups": list(DEFAULT_GROUPS), "checks": True, "diffs_run": None}
CHECKS_PENDING = "vectors and typical norm written; the checks and the README are pending (scripts/vectors/build.py --checks-only)"


def check_experiment(experiment: str | Path | None) -> None:
    """The experiment file (if any) holds only keys this stage reads: TOP_KEYS at the top level, PAPERS_KEYS in
    ``papers`` and VECTOR_KEYS in ``grid``, a key's old name included (ConfigError names the unknown keys)."""
    check_experiment_file(experiment, STAGE, {None: TOP_KEYS, "papers": PAPERS_KEYS,
                                              "grid": (*VECTOR_KEYS, *old_column_names(VECTOR_KEYS))})


def run_settings_of(grid: dict | None) -> dict:
    """base.yaml -> vectors with the experiment's ``grid`` on top (an old key name read as today's), both checked
    (VECTOR_KEYS)."""
    base = check_keys(load_config()["vectors"], VECTOR_KEYS, "config/base.yaml vectors")
    vcfg = {**base, **check_keys(with_new_group_keys(grid, VECTOR_KEYS), VECTOR_KEYS, "grid of the vectors experiment")}
    if vcfg["negatives"] not in NEGATIVES:
        raise ConfigError(f"vectors.negatives must be one of {NEGATIVES}, got {vcfg['negatives']!r}")
    return vcfg


def recorded_settings(settings: dict) -> dict:
    """A vectors run's stored settings with today's key names (``n_states_controls`` of a run before 2026-10-18 ->
    ``n_states_unknown``) and, for a run made before ``groups``, ``checks`` and ``diffs_run`` existed, the values it
    ran with (BEFORE_GROUPS_AND_CHECKS), so a run continued later is compared on what it means, not on its spelling."""
    if not settings:
        return settings
    return {**BEFORE_GROUPS_AND_CHECKS, **with_new_group_settings(settings, VECTOR_KEYS)}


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


def model_work(run_dir: str | Path, method: str, build: list[dict], tune: list[dict]) -> dict[str, int]:
    """What a run still needs the model for, from its files alone: build papers without a difference in
    diffs_<method>.pt, tune papers without states in states_tune.pt, and the typical norm when typical_norm.csv
    is missing; {} when nothing is left (then no model is loaded). Example: a run killed during the checks has
    every file -> {}; one killed after 1,200 of 2,840 build papers -> {"build papers": 1640, "tune papers":
    766, "typical_norm.csv": 1}."""
    left = {}
    n = len(pending(diffs_file(run_dir, method), build))
    if n:
        left["build papers"] = n
    n = len(pending(states_file(run_dir), tune))
    if n:
        left["tune papers"] = n
    if not (Path(run_dir) / TYPICAL_NORM_FILE).exists():
        left[TYPICAL_NORM_FILE] = 1
    return left


def run_vectors(method: str | None = None, model: str | None = None, tag: str | None = None, run_dir: str | None = None,
                split_tag: str | None = None, label_run: str | None = None, limit: int | None = None,
                experiment: str | None = None, compare_runs: list[str] | None = None, grid: dict | None = None,
                papers: dict | None = None, checks_only: bool = False, no_checks: bool = False,
                accept_code_change: str | None = None, diffs_run: str | None = None) -> Path:
    """The entry point of scripts/vectors/build.py. ``method``: c1 or c2 (one per run; default the grid's,
    else base.yaml vectors.method); ``model``: a models.yaml name; ``label_run``: must be the split's label
    run (the default); ``compare_runs``: other vectors runs of the same split whose vectors are compared with
    this run's (cosines between methods); ``grid``: the experiment's grid, this run's values for base.yaml ->
    vectors (``checks: false`` keeps no tune states and runs no checks); ``papers``: the experiment's papers section
    without its limit (``groups``, ``group_column``, ``bins``: which build papers, selection.py); ``diffs_run``: a
    vectors run whose differences this run reads instead of computing them (reuse.py; no model). Everything that
    needs no model is checked before the model is loaded, and the model is loaded only for what is left to compute
    (``model_work``): a re-run whose differences, states and typical norm are stored loads none and goes straight
    to the vectors, the checks and the report (assemble.py). ``no_checks``: stop after the vectors and the typical
    norm with the run card at status partial (the GPU job of submit.sh --checks-job); ``checks_only``: refuse to load
    a model (the CPU job that follows it), so a run that still needs one is refused instead of started on a CPU
    node. ``accept_code_change``: the user's reason to continue this run across a code change that could change a
    run's rows in general (--accept-code-change; runs.check_settings records it in run.json)."""
    from ...llm.loading import IDENTITY_KEYS

    check_experiment(experiment)
    cfg = load_config()
    vcfg = run_settings_of(grid)
    method = method or vcfg["method"]
    module = method_module(method)
    negatives, checks_on = vcfg["negatives"], bool(vcfg["checks"])
    bins = list(cfg["prepare"]["bins"])
    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    selection = {k: v for k, v in (papers or {}).items() if k != "limit"}
    group_column, paper_bins = build_selection(selection, bins)
    build_from = build_groups(selection)
    split_sha = sha256_file(split_file(split_tag))
    split_label = card.get("label_run") or card["source_run"]
    if label_run and not same_run(label_run, split_label):
        raise runs.UpstreamError(f"label run {label_run} is not the label run of split {split_tag!r} ({split_label}): the "
                                 "margins and the strong subset would describe other papers than the split's groups (data.md)")
    label_dir = upstream.check_upstream(split_label, spec["name"], smoke)
    allowed = tight_known(label_dir, group_column)            # None = every known build paper; else the tightened rule's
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
    build = build_papers(split_df, build_from, limit, papers, paper_bins, allowed, group_column, split_tag)
    tune = (papers_of(split_df, [TUNE], [KNOWN], limit, papers)
            + papers_of(split_df, [TUNE], {UNKNOWN: int(vcfg["n_states_unknown"])}, limit, papers)) if checks_on else []
    hf_id = spec["hf_id"]
    settings = {"step": STAGE, "model": hf_id, "method": method, "split_tag": split_tag, "label_run": runs.run_ref(label_dir),
                "limit": limit, "groups": list(build_from), "group_column": group_column,
                "bins": ALL_BINS if paper_bins is None else list(paper_bins), "split_sha256": split_sha,
                "position": module.POSITION, "seed": int(cfg["seed"]), "diffs_run": None,
                **{k: vcfg[k] for k in VECTOR_KEYS if k != "method"}}
    source = reuse.source_of(diffs_run, spec["name"], smoke, settings, recorded_settings) if diffs_run else None
    pool = papers_of(split_df, [BUILD], groups, papers=papers)      # every build-part paper, every bin: the first sources
    tune_all = papers_of(split_df, [TUNE], groups, papers=papers)
    dev = pool + tune_all                                                        # the fallback pool: build + tune, never test
    held_out = tune_all + papers_of(split_df, [TEST], groups, papers=papers)
    records = (reuse.records_of(source, build) if source else
               build_records(negatives, build, pool, items, bins, int(cfg["seed"]), dev_papers=dev))
    build_items = items_from_records(records, build)
    leakage = leakage_share(build_items, held_out)
    per_paper, n_dev = lists_per_paper(records), n_from_dev_pool(records)
    distance = bin_distance_summary(bin_distances(records, papers, bins))
    typical_papers = [build[i] for i in spaced_indexes(len(build), limit or int(vcfg["n_typical_papers"]))]
    origin = (f"the diffs run {runs.run_ref(source)}" if source else "their team items" if negatives == MEASURE_ITEMS
              else f"a pool of {len(pool)} build papers, then {len(dev)} build + tune papers")
    print(f"[vectors] method {method}: {len(build)} build papers of {'+'.join(build_from)} (column {group_column}, bins "
          f"{bins_label(paper_bins)}; {len(build_items)} with false lists from {origin}); "
          f"lists per build paper: {', '.join(f'{k}: {v}' for k, v in per_paper.items())} ({n_dev} from the dev pool); "
          f"false lists per bin distance from their paper's bin: {distance['counts']}; "
          f"{len(tune)} tune papers for states (checks {'on' if checks_on else 'off'}), {len(typical_papers)} papers for the "
          f"typical norm; leakage share of the build texts over {len(held_out)} tune + test papers: {leakage:.3f}")

    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit), method=run_group(method))
    run_dir.mkdir(parents=True, exist_ok=True)
    if source:
        theirs = (runs.read_run_card(source) or {}).get("settings") or {}
        settings = {**settings, "diffs_run": runs.run_ref(source), **{k: theirs[k] for k in IDENTITY_KEYS if k in theirs}}
    runs.check_settings(run_dir, settings, ignore=() if source else IDENTITY_KEYS, accept_code_change=accept_code_change,
                        recorded_as=recorded_settings)       # the identity: once the model is loaded (or the diffs run's)
    write_jsonl(run_dir / BUILD_FALSE_LISTS_FILE, records)
    card_fields = {"upstream_runs": [runs.run_ref(label_dir), *([runs.run_ref(source)] if source else []), *(compare_runs or [])],
                   "split_name": split_tag, **runs.experiment_entry(experiment)}
    if source:
        diffs, states, typical = reuse.tensors_of(source, method, build, tune)
        write_table(run_dir, TYPICAL_NORM_FILE, typical)
        if not runs.read_run_card(run_dir):
            runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings, status=runs.STARTED, **card_fields)
        print(f"[vectors] the differences of {len(diffs['paper_ids'])} build papers read from {runs.run_ref(source)}; no model is loaded")
    else:
        diffs, states, typical = compute_tensors(run_dir, method, build, build_items, tune, items, typical_papers, settings,
                                                 checks_only, cfg, vcfg, card_fields)
    if not diffs["paper_ids"]:
        raise runs.UpstreamError(f"no build paper has false lists: no vector can be built ({len(build)} build papers)")
    margins, strong = label_info(label_dir, diffs["paper_ids"])
    vectors, manifest, wmean_info = vectors_of(run_dir, diffs, method, margins, vcfg, build_from, group_column, paper_bins)
    if no_checks:
        runs.write_run_card(run_dir, status=runs.PARTIAL, one_line_result=CHECKS_PENDING)
        print(f"[vectors] {CHECKS_PENDING} -> {run_dir}")
        return run_dir
    summary = {"diffs_file": f"{runs.run_ref(source)}/{diffs_file(source, method).name}" if source else diffs_file(run_dir, method).name,
               "n_build": len(build), "negatives": negatives, "leakage": leakage,
               "n_held_out": len(held_out), "n_short_lists": sum(1 for r in records if 0 < len(r["lists"]) < N_FALSE),
               "n_pool_fallback": n_dev, "lists_per_paper": per_paper, "bin_distance": distance, "group_column": group_column,
               "bins": bins_label(paper_bins), "groups": list(build_from)}
    bin_of = {p["paper_id"]: p["citation_bin"] for p in build}
    return assemble(run_dir, method, diffs, states if checks_on else None, typical, vectors, manifest, wmean_info, margins,
                    strong, vcfg, int(cfg["seed"]), bins, bin_of, others, summary)


def compute_tensors(run_dir: Path, method: str, build: list[dict], build_items: dict, tune: list[dict], items: dict,
                    typical_papers: list[dict], settings: dict, checks_only: bool, cfg: dict, vcfg: dict,
                    card_fields: dict) -> tuple[dict, dict, object]:
    """The differences, the tune states and the typical norm of a run that computes its own: the model is loaded only
    for what the run folder lacks (``model_work``), never with ``checks_only`` (refused instead); the run card is
    written when the model is first loaded. Returns ``(diffs, states, typical)``."""
    from ...llm.loading import free_memory, load_model, model_identity

    left = model_work(run_dir, method, build, tune)
    if checks_only and (left or not runs.read_run_card(run_dir)):
        missing = [f"{k}: {v}" for k, v in left.items()] + ([] if runs.read_run_card(run_dir) else ["no run.json"])
        raise runs.RunConfigError(f"{run_dir} is not ready for --checks-only ({', '.join(missing)}): the GPU job (build.py "
                                  "without --checks-only) computes these first.")
    if not left:
        diffs, states = load_collected(diffs_file(run_dir, method)), load_collected(states_file(run_dir)) or no_states()
        print(f"[vectors] nothing left for the model: the differences of {len(diffs['paper_ids'])} build papers, the states of "
              f"{len(states['paper_ids'])} tune papers and {TYPICAL_NORM_FILE} are stored; no model is loaded")
        return diffs, states, load_typical_norm(run_dir)
    hf_id = settings["model"]
    print(f"loading {hf_id} ... (for the model: {', '.join(f'{k}: {v}' for k, v in left.items())})")
    m, tokenizer = load_model(hf_id)
    settings = {**settings, **model_identity(m, tokenizer)}
    runs.check_settings(run_dir, settings, recorded_as=recorded_settings)
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings, status=runs.STARTED, **card_fields)
    diffs = collect_diffs(m, tokenizer, build, method, build_items, run_dir)
    states = collect_states(m, tokenizer, tune, method, items, run_dir) if tune else no_states()
    if TYPICAL_NORM_FILE in left:
        typical = typical_norm_table(m, tokenizer, typical_papers, int(cfg["model"]["max_new_tokens"]), int(vcfg["norms_batch_size"]))
        write_table(run_dir, TYPICAL_NORM_FILE, typical)
    else:
        typical = load_typical_norm(run_dir)
    m = tokenizer = None                               # the GPU work is over: the CPU part holds no model
    print(f"[vectors] model released before the CPU part ({free_memory()})")
    return diffs, states, typical
