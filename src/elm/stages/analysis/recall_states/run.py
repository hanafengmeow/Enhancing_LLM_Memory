"""E6 as a run of its own (analysis/pipeline.run_analysis hands over here once the filter run is checked).

0. Before the model is loaded: the options (``OPTION_KEYS``, all from the experiment's grid, every one required:
   code.md, no second default in the code); the split exists and its label run was labelled from THIS filter run
   (data.md: upstream runs agree with each other); the run folder (finished, other settings, other code: common/runs.
   check_settings; ``accept_code_change``, the user's reason, continues the CPU part from stored states across a
   code change that cannot touch them, data.md, and is refused when no states are stored).
1. The papers of the split's ``parts`` and ``groups`` (split/results.papers_of) whose stored open answer is mixed
   (names.py), ``limit`` of them evenly spaced (a smoke test; the limit applies after the mixed answers are known, so
   a smoke test of 5 papers reads 5 mixed answers).
2. The GPU part (measure.py), unless the run folder (or ``states_run``, a finished E6 run) already holds the names
   table and the tensors: then no model is loaded, and the counts of the GPU part come from the run card, or, when
   the card never got them (a crash between the states and the card), are computed again from the answers and the
   names table (``recover_counts``), never written as zeros. The loaded model's identity (llm/loading.model_identity)
   must be the filter run's (the same weights and chat template wrote the answers), else refused. ``cpu_only``
   refuses to load a model (the CPU job after the GPU job). The run card is at status partial between the two parts.
3. The CPU part (probe.py) and the run's files (report.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ....authorship.papers import load_candidate_papers
from ....common import runs, upstream
from ....common.config import ConfigError
from ....common.files import sha256_file, spaced_indexes
from ....llm.loading import IDENTITY_KEYS
from ...filter.results import OPEN_FILE, load_measure_open
from ...prepare.results import papers_file
from ...split.results import papers_of, require_split, split_file
from ..results import AUC, BASELINES, COLUMNS, HEADS, NAMES, STAGE, entry_file
from . import measure
from .names import MADE_UP, TRUE, labelled_names, surname_counts
from .probe import common_surname_min_count, probe_tables
from .report import write_recall_states_run

OPTION_KEYS = ("batch_size", "n_folds", "n_common_surnames", "seed", "probe_l2", "probe_iters", "n_label_shuffles")   # grid.<key> of E6
GPU_COUNT_KEYS = ("n_papers_no_title", "n_fallback", "n_retokenised", "n_no_token")   # the counts plan_row adds
STATES_PENDING = ("the states are written (the names table, e6_hidden.pt, e6_readouts.pt); the AUC tables are pending: the same "
                  "command again (the model is not loaded a second time), or --cpu-only")


def check_options(options) -> dict:
    """The E6 settings, every key of OPTION_KEYS and no other (ConfigError): whole numbers >= 1 for ``batch_size``,
    ``n_common_surnames`` and ``probe_iters``, >= 2 for ``n_folds``, >= 0 for ``n_label_shuffles`` (0: no shuffle
    null), any whole number for ``seed``, a number > 0 for ``probe_l2``."""
    options = dict(options or {})
    unknown, missing = sorted(set(options) - set(OPTION_KEYS)), [k for k in OPTION_KEYS if k not in options]
    if unknown or missing:
        raise ConfigError(f"E6 needs grid.{{{', '.join(OPTION_KEYS)}}}: missing {missing}, unknown {unknown}")

    def whole(v, least):
        return isinstance(v, int) and not isinstance(v, bool) and v >= least
    for key, least in (("batch_size", 1), ("n_common_surnames", 1), ("probe_iters", 1), ("n_folds", 2), ("n_label_shuffles", 0),
                       ("seed", -2 ** 63)):
        if not whole(options[key], least):
            raise ConfigError(f"grid.{key} must be a whole number >= {least}, got {options[key]!r}")
    if isinstance(options["probe_l2"], bool) or not isinstance(options["probe_l2"], (int, float)) or options["probe_l2"] <= 0:
        raise ConfigError(f"grid.probe_l2 must be a number > 0, got {options['probe_l2']!r}")
    return {k: options[k] for k in OPTION_KEYS}


def check_label_run(split_card: dict, filter_ref: str, split_tag: str) -> str:
    """The split's label run (its card.json ``label_run``, else ``source_run``) is here and was labelled from the
    filter run whose answers are read (its run.json names it among ``upstream_runs`` or as ``settings.filter_run``);
    UpstreamError otherwise. Returns the label run's reference."""
    ref = split_card.get("label_run") or split_card.get("source_run")
    card = runs.read_run_card(runs.resolve_run(ref)) if ref else None
    if card is None:
        raise runs.UpstreamError(f"the label run {ref!r} of split {split_tag!r} is not here: its groups cannot be tied to the filter run")
    named = [*(card.get("upstream_runs") or []), (card.get("settings") or {}).get("filter_run")]
    if filter_ref not in named:
        raise runs.UpstreamError(f"split {split_tag!r} was labelled by {ref} from {[n for n in named if n]}, not from the filter run "
                                 f"{filter_ref} whose answers are read: the groups would describe other answers")
    return runs.run_ref(runs.resolve_run(ref))


def check_identity(filter_card: dict, identity: dict) -> list[str]:
    """The loaded model is the one that wrote the answers: every identity key the filter run recorded
    (model_revision, chat_template_sha256) must be the loaded model's; UpstreamError otherwise. A key either side
    lacks is not compared; the keys compared are printed and returned (none: nothing tied the model to the answers)."""
    recorded = filter_card.get("settings") or {}
    compared = []
    for key in IDENTITY_KEYS:
        if recorded.get(key) and identity.get(key):
            compared.append(key)
            if recorded[key] != identity[key]:
                raise runs.UpstreamError(f"the loaded model's {key} {str(identity[key])[:12]} is not the filter run's {str(recorded[key])[:12]}: "
                                         "the answers were written by other weights or another chat template")
    print(f"[analysis] E6: the loaded model's identity compared with the filter run's on {', '.join(compared) if compared else 'NO key'} "
          f"(of {', '.join(IDENTITY_KEYS)})" + ("" if compared else ": the filter run recorded none; the match is not checked"))
    return compared


def select_mixed(papers: list[dict], rows: dict[str, dict], limit: int | None) -> tuple[list[tuple], dict]:
    """The papers with a mixed answer (names.labelled_names), as ``(paper, text, finish_reason, names, n_tokens)``
    (``n_tokens``: the filter run's token count of the answer) in the papers' order, ``limit`` of them evenly spaced
    (common/files.spaced_indexes); the counts: the papers asked, those without an answer, the mixed ones, the weak
    names and the names not found in their text."""
    counts = {"n_papers_asked": len(papers), "n_without_answer": 0, "n_mixed": 0, "n_weak": 0, "n_not_in_text": 0}
    mixed = []
    for p in papers:
        r = rows.get(p["paper_id"])
        if r is None:
            counts["n_without_answer"] += 1
            continue
        names, c = labelled_names(p["authors"], r.get("generated_text"), r.get("finish_reason"))
        if not c["mixed"]:
            continue
        counts["n_mixed"] += 1
        counts["n_weak"] += c["n_weak"]
        counts["n_not_in_text"] += c["n_not_in_text"]
        mixed.append((p, r.get("generated_text") or "", r.get("finish_reason"), names, r.get("n_tokens")))
    return [mixed[i] for i in spaced_indexes(len(mixed), limit)], counts


def recover_counts(selected: list[tuple], counts: dict, table: pd.DataFrame) -> dict:
    """The GPU part's counts (GPU_COUNT_KEYS) read back from the names table when the partial card never got them:
    ``n_fallback`` and ``n_retokenised`` from the rows' flags (one per paper), ``n_papers_no_title`` = the selected
    papers with no row, ``n_no_token`` = the labelled names of the papers with rows minus their rows; marked
    ``counts_recovered`` 1 (a paper whose every name had no token would count as without the title here)."""
    per_paper = table.drop_duplicates("paper_id")
    with_rows = set(per_paper["paper_id"])
    return {**counts, "n_fallback": int(per_paper["fallback"].sum()), "n_retokenised": int(per_paper["retokenised"].sum()),
            "n_papers_no_title": sum(p["paper_id"] not in with_rows for p, *_ in selected),
            "n_no_token": sum(len(names) for p, _, _, names, _ in selected if p["paper_id"] in with_rows) - len(table),
            "counts_recovered": 1}


def check_states_run(ref: str, settings: dict) -> Path:
    """A finished E6 run whose states this run reads instead of loading the model: complete, the same model, the
    same filter run and split (UpstreamError otherwise). Returns its folder."""
    folder = upstream.check_upstream(ref, settings["model"])
    theirs = (runs.read_run_card(folder) or {}).get("settings") or {}
    for key in ("filter_run", "split_sha256", "parts", "groups", "limit"):
        if theirs.get(key) != settings.get(key):
            raise runs.UpstreamError(f"E6 run {ref} has {key} {theirs.get(key)!r}, this run {settings.get(key)!r}: its states are of other names")
    if not measure.has_states(folder):
        raise runs.UpstreamError(f"E6 run {ref} holds no states (e6_hidden.pt is not here: fetch it from the backup, docs/offsite_data.md)")
    return folder


def counts_table(table: pd.DataFrame, tensors: dict, counts: dict) -> pd.DataFrame:
    """e6.csv (COLUMNS["E6"]): one row of counts from the names table, the tensors and the GPU part's counts."""
    hidden, attention = tensors["hidden"], tensors["attention"]
    row = {"n_papers": int(table["paper_id"].nunique()), "n_names": len(table), "n_true": int((table["kind"] == TRUE).sum()),
           "n_made_up": int((table["kind"] == MADE_UP).sum()),
           **{k: int(counts.get(k, 0)) for k in ("n_weak", "n_not_in_text", *GPU_COUNT_KEYS)},
           "n_layers": int(hidden.shape[2]) if hidden.dim() == 4 else 0, "n_heads": int(attention.shape[3]) if attention.dim() == 4 else 0,
           "d_model": int(hidden.shape[3]) if hidden.dim() == 4 else 0}
    return pd.DataFrame([row], columns=list(COLUMNS["E6"]))


def run_recall_states(filter_dir: Path, filter_card: dict, papers_sha: str, split_tag: str | None, parts, groups, limit: int | None,
                      options, tag: str | None = None, run_dir: str | Path | None = None, experiment: str | Path | None = None,
                      cpu_only: bool = False, states_run: str | None = None, papers: list[dict] | None = None, loaded=None,
                      accept_code_change: str | None = None) -> Path:
    """E6 on the checked filter run (module docstring); written to data/runs/analysis/<date>_<model>_<tag>/ (``run_dir``:
    another folder; the tag default ``full``, or ``smoke<N>`` with a limit). ``papers`` (tests only) replaces
    data/prepared/papers_9108.csv; ``loaded`` (tests only) is ``(model, tokenizer)`` instead of loading the filter
    run's model. Returns the run folder."""
    opts = check_options(options)
    if not split_tag or not parts or not groups:
        raise ConfigError("E6 needs the split and the papers' parts and groups (split: v3, papers: {parts: [build], groups: [known]})")
    parts, groups = [str(p) for p in parts], [str(g) for g in groups]
    model = str(filter_card.get("model") or "")
    if not model:
        raise runs.UpstreamError(f"the filter run {runs.run_ref(filter_dir)} names no model: nothing to load")
    filter_ref = runs.run_ref(filter_dir)
    split_df, split_card = require_split(split_tag)
    label_ref = check_label_run(split_card, filter_ref, split_tag)
    settings = {"step": STAGE, "entries": ["E6"], "filter_run": filter_ref, "split_tag": split_tag,
                "split_sha256": sha256_file(split_file(split_tag)), "parts": parts, "groups": groups, "limit": limit,
                "papers_sha256": papers_sha, "model": model, "states_run": None, **opts}
    source = check_states_run(states_run, settings) if states_run else None
    if source:
        settings["states_run"] = runs.run_ref(source)
    out = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, model, tag or runs.default_tag(limit))
    resume = bool(source) or measure.has_states(out)
    if accept_code_change and not resume:
        raise runs.RunConfigError(f"--accept-code-change continues the CPU part from stored states only, and {out} holds no E6 states "
                                  "(nothing complete is kept across a code change): run the GPU part under a new --tag")
    runs.check_settings(out, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change if resume else None)
    out.mkdir(parents=True, exist_ok=True)              # after the checks: a refused run leaves no folder
    stored = (runs.read_run_card(out) or {}).get("settings") or {}
    upstream_runs = [filter_ref, label_ref, *([settings["states_run"]] if source else [])]
    card_fields = {"upstream_runs": upstream_runs, **runs.experiment_entry(experiment)}
    files = {"papers": papers_file(), "open": filter_dir / OPEN_FILE, "split": split_file(split_tag)}
    all_papers = papers or load_candidate_papers()

    def selection() -> tuple[list[tuple], dict, int]:
        chosen = papers_of(split_df, parts, groups, None, all_papers)
        rows = {r["paper_id"]: r for r in load_measure_open(filter_dir)}
        selected, counts = select_mixed(chosen, rows, limit)
        return selected, counts, len(chosen)

    if resume:
        where = source or out
        table, tensors = measure.load_states(where)
        counts = dict(((runs.read_run_card(where) or {}).get("checks") or {}).get("E6") or {})
        if not all(k in counts for k in GPU_COUNT_KEYS):
            selected, counts, _ = selection()
            counts = recover_counts(selected, counts, table)
            print(f"[analysis] E6: {runs.run_ref(where)} holds the states but not the GPU part's counts: computed again from the answers "
                  f"and the names table (checks.E6 counts_recovered)")
        settings.update({k: v for k, v in ((runs.read_run_card(where) or {}).get("settings") or {}).items() if k in IDENTITY_KEYS})
        files.update({f"states:{k}": f for k, f in measure.states_files(where).items()} if source else {})
        print(f"[analysis] E6: the states of {len(table)} names read from {runs.run_ref(where)}; no model is loaded")
    elif cpu_only:
        raise runs.RunConfigError(f"{out} holds no E6 states and --cpu-only loads no model: run the GPU part first (the same command "
                                  "without --cpu-only), or name a finished E6 run with --states-run")
    else:
        from ....llm.loading import free_memory, load_model, model_identity

        selected, counts, n_chosen = selection()
        if not selected:
            raise runs.UpstreamError(f"no mixed answer among the {n_chosen} papers of {'+'.join(parts)} / {'+'.join(groups)} of split "
                                     f"{split_tag!r} ({counts['n_without_answer']} without an answer): nothing to read")
        print(f"[analysis] E6: {len(selected)} of {counts['n_mixed']} mixed answers among {n_chosen} papers; loading {model} ...")
        m, tokenizer = loaded or load_model(model)
        identity = model_identity(m, tokenizer)
        check_identity(filter_card, identity)
        settings.update(identity)
        runs.check_settings(out, settings)
        if not runs.read_run_card(out):
            runs.write_run_card(out, date=runs.today(), step=STAGE, model=model, settings=settings, status=runs.STARTED, **card_fields)
        counts.update(dict.fromkeys(GPU_COUNT_KEYS, 0))
        plans = [plan for p, text, _, names, n_tokens in selected
                 if (plan := measure.plan_row(tokenizer, p, text, names, counts, n_tokens)) is not None]
        table, tensors = measure.measure(m, tokenizer, plans, surname_counts(all_papers), int(opts["batch_size"]))
        measure.save_states(out, table, tensors)
        m = tokenizer = None
        print(f"[analysis] E6: the states of {len(table)} names written; model released ({free_memory()})")
        runs.write_run_card(out, status=runs.PARTIAL, one_line_result=STATES_PENDING, checks={"E6": counts})
    settings.update({k: v for k, v in stored.items() if k in IDENTITY_KEYS and k not in settings})

    min_count = common_surname_min_count(surname_counts(all_papers), int(opts["n_common_surnames"]))
    tables, folds, heads_null = probe_tables(table, tensors, opts, min_count)
    e6 = counts_table(table, tensors, counts)
    counts = {**counts, **e6.iloc[0].to_dict(), "common_surname_min_count": min_count, "heads_shuffled_max": heads_null,
              "n_names_per_fold": [int((folds == f).sum()) for f in range(int(opts["n_folds"]))] if len(folds) else []}
    inputs = {k: runs.file_entry(f) for k, f in files.items() if f.exists()}
    write_recall_states_run(out, {entry_file("E6"): e6, entry_file("E6", NAMES): table, entry_file("E6", AUC): tables["auc"],
                                  entry_file("E6", HEADS): tables["heads"], entry_file("E6", BASELINES): tables["baselines"]},
                            counts, settings, model, upstream_runs, inputs, experiment)
    print(f"[analysis] E6: {counts['n_papers']} papers, {counts['n_true']} true and {counts['n_made_up']} made-up names -> {out}")
    return out
