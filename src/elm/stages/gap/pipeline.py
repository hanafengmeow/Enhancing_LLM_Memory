"""Step 1.5 (gap): how far is each paper from being said? For every paper of data/prepared/candidates.jsonl,
the unsteered log p of the true list, of 19 real teams of other papers, of each true author alone and of the
model's own first name (from the filter run), written as answers to the open question (candidates.py). No
split is needed; the label stage computes the margins. Output: data/runs/gap/<date>_<model>_<tag>/
(candidate_logp.jsonl, bin_table.csv, run.json, README.md).

Every check that needs no model runs before the model is loaded (``run_gap``): the experiment file's keys
(``check_experiment``), the filter run, the prepared files, the run folder with its settings, code commit and
upstream runs; a folder that already holds the complete run with the same settings is reported and returned
without loading anything (a later task of a cluster chain). With ``shard`` = (K, N) the run scores every N-th
paper into the shard folder ``<tag>.shard<K>of<N>`` (common/shards.py), and ``merge_shards`` = N puts the N
shard folders together (merge.py) without a model.
"""

from __future__ import annotations

from pathlib import Path

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, check_experiment as check_experiment_file, model_spec
from ...common.shards import shard_tag, take_shard
from ..filter.results import load_own_first_names
from ..prepare.results import load_candidates
from ...llm.loading import IDENTITY_KEYS
from .candidates import batch_size_of, candidates_settings, check_run, input_hashes, score_candidates
from .results import STAGE

# The keys of an experiment file this stage reads (config/experiments/README.md), per level; any other key is
# refused before anything is loaded, so a misspelt key never falls back to a default unnoticed.
TOP_KEYS = ("description", "stage", "model", "tag", "filter_run", "papers", "grid")
PAPERS_KEYS = ("limit",)
GRID_KEYS = ("batch_size",)


def check_experiment(experiment: str | Path | None) -> None:
    """The experiment file (if any) holds only keys this stage reads: TOP_KEYS at the top level, PAPERS_KEYS
    in ``papers`` and GRID_KEYS in ``grid`` (common.config.check_keys; ConfigError names the unknown keys).
    Without it, a typo such as ``batch_sise`` would run with the base.yaml value unnoticed, and a key of the
    old path (``split``, ``answers_run``) would be silently ignored."""
    check_experiment_file(experiment, STAGE, {None: TOP_KEYS, "papers": PAPERS_KEYS, "grid": GRID_KEYS})


def run_gap(model: str | None = None, tag: str | None = None, run_dir: str | None = None,
            filter_run: str | None = None, limit: int | None = None, batch_size: int | None = None,
            experiment: str | None = None, shard: tuple[int, int] | None = None,
            merge_shards: int | None = None, accept_code_change: str | None = None) -> Path:
    """The entry point of scripts/gap/run.py: every paper of data/prepared/candidates.jsonl (``limit``: N
    papers evenly spaced through the list; ``shard`` = (K, N): papers K, K+N, ... of those, into the shard
    folder ``<tag>.shard<K>of<N>``, common/shards.py), the own first names of ``filter_run`` (a measure run of
    the filter stage: exists, complete, same model; a smoke test only warns), the model (a models.yaml name),
    one run folder. Every check that needs no model comes first (module docstring); a folder that already
    holds the complete run with these settings is returned without loading the model, and one with other
    settings is refused. ``merge_shards`` = N: no model is loaded, the N shard folders of this run are merged
    into ``<date>_<model>_<tag>`` (or ``run_dir``) and summarised (merge.py). Returns the run folder. ``accept_code_change``: the user's reason to continue this run across a code change that could change a run's rows in general (--accept-code-change; runs.check_settings records it in run.json)."""
    from ...llm.loading import load_model

    check_experiment(experiment)
    spec, smoke = model_spec(model), limit is not None
    if merge_shards is not None:
        from .merge import merge_gap
        out_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit))
        merge_gap(out_dir, int(merge_shards))
        print(f"done -> {out_dir}")
        return out_dir
    if not filter_run:
        raise ConfigError("the gap stage needs the filter run whose open answers give the model's own first "
                          "name: --filter-run filter/<run id> (or filter_run: in the experiment file)")
    filter_dir = upstream.check_upstream(filter_run, spec["name"], smoke)
    own = load_own_first_names(filter_dir)
    inputs = input_hashes()
    candidates = load_candidates()
    if not candidates:
        raise ConfigError("data/prepared/candidates.jsonl is not built: scripts/prepare/build_team_items.py")
    papers = take_shard(load_candidate_papers(limit), shard)
    batch_size = batch_size_of(batch_size)
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], shard_tag(tag or runs.default_tag(limit), shard))
    filter_ref = runs.run_ref(filter_dir)
    settings = candidates_settings(spec["hf_id"], batch_size, limit, filter_ref, inputs, shard)
    if runs.is_finished(run_dir):                 # the same run again (a chain's next task): nothing to do
        diff = runs.settings_diff((runs.read_run_card(run_dir) or {}).get("settings") or {}, settings, IDENTITY_KEYS)
        if diff:
            raise runs.RunConfigError(f"{runs.run_ref(run_dir)} is a complete run with other settings "
                                      f"({', '.join(diff)}): a finished run is never rewritten; use a new --tag.")
        print(f"[gap] {runs.run_ref(run_dir)} is already complete: nothing to do, not rewritten")
        return run_dir
    check_run(run_dir, settings, [filter_ref], ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)

    print(f"loading {spec['hf_id']} ...")
    m, tokenizer = load_model(spec["hf_id"])
    fields = {"upstream_runs": [filter_ref], **runs.experiment_entry(experiment)}
    score_candidates(m, tokenizer, run_dir, papers, candidates, own, batch_size=batch_size, model_id=spec["hf_id"],
                     card_fields=fields, limit=limit, filter_run=filter_ref, inputs=inputs, shard=shard)
    print(f"done -> {run_dir}")
    return run_dir
