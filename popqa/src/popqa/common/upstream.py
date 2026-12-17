"""Reading back a GPU step's run as a later step needs it: every shard of one run (folders
``<date>_<model>_<tag>.shard<K>of<N>``, any date; or the unsharded ``<date>_<model>_<tag>``), each complete, all with
the same settings but the shard (the prompt, the inputs, the model identity), and together holding every text of the
run's list exactly once. Anything else is refused (UpstreamError), so a later step never reads a partial run."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import runs_dir
from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug, read_run_card, run_ref
from shared_core.common.shards import SHARD_FIELD, shard_tag

from .answer_run import run_texts, scope_of


def _complete(step: str, model: str, tag: str) -> list[Path]:
    """The complete runs of ``step`` whose folder is ``<date>_<model>_<tag>`` (a longer tag is another tag). A run is
    bound by its card, not by its folder name alone (the reviewer, 2026-12-17): its card must name ``model`` in its
    settings and the folder's name as its run_id, else UpstreamError (another model's run in a renamed folder, a moved
    run)."""
    out = []
    for p in sorted(runs_dir(step).glob(f"*_{model_slug(model)}_{tag}")):
        card = read_run_card(p) or {}
        if p.is_dir() and p.name.split("_", 2)[2:] == [tag] and card.get("status") == COMPLETE:
            if (card.get("settings") or {}).get("model") != model:
                raise UpstreamError(f"{step}/{p.name}: its run card says model {(card.get('settings') or {}).get('model')!r}, "
                                    f"not {model!r}")
            if card.get("run_id") != p.name:
                raise UpstreamError(f"{step}/{p.name}: its run card's run_id is {card.get('run_id')!r}: the folder was "
                                    "renamed or moved")
            out.append(p)
    return out


def shard_runs(step: str, model: str, tag: str, n_shards: int) -> list[Path]:
    """The one complete run of each shard (``n_shards`` 1: the unsharded run), in shard order; UpstreamError when a
    shard has none or two."""
    found = []
    for k in range(1, n_shards + 1):
        want = tag if n_shards == 1 else shard_tag(tag, (k, n_shards))
        runs = _complete(step, model, want)
        if len(runs) != 1:
            raise UpstreamError(f"{len(runs)} complete runs tagged {want} under {step}/ (exactly one is needed)")
        found.append(runs[0])
    return found


def check_agree(runs: list[Path], what: str) -> dict:
    """The settings the runs share (all but the shard and the text count); UpstreamError when they differ."""
    settings = [{k: v for k, v in (read_run_card(r) or {})["settings"].items() if k not in (SHARD_FIELD, "n_texts")}
                for r in runs]
    if any(s != settings[0] for s in settings[1:]):
        raise UpstreamError(f"the shards of {what} differ in their settings")
    return settings[0]


def read_rows(step: str, model: str, tag: str, n_shards: int, out_name: str, key) -> tuple[list[dict], list[dict], list[Path]]:
    """``(rows, texts, runs)``: every row of the run's shards (``key(row)`` its text id), the texts the run answered
    (answer_run.run_texts with the limit and the scope the shards recorded) and the shard folders. Refused: shards whose settings
    differ but for the shard; a missing rows file (fetch it from Hugging Face); a text id with no row, or a row for a
    text outside the run's list, or a shard holding a text of another shard."""
    runs = shard_runs(step, model, tag, n_shards)
    settings = check_agree(runs, f"{step}/{tag}")
    texts = run_texts(settings["limit"], None, scope_of({"settings": settings}))
    want = {t["text_id"] for t in texts}
    rows, owner = [], {}
    for r in runs:
        f = r / out_name
        if not stored_path(f).exists():
            raise UpstreamError(f"{run_ref(r)}: no {out_name}(.gz) here; fetch it: python core/scripts/fetch.py "
                                f"--experiment popqa --runs {run_ref(r)}")
        for row in iter_jsonl_resume(f):
            tid = key(row)
            if tid not in want:
                raise UpstreamError(f"{run_ref(r)}: a row of text {tid}, which is not in the run's list")
            if owner.setdefault(tid, r) != r:
                raise UpstreamError(f"text {tid} is in two shards: {run_ref(owner[tid])} and {run_ref(r)}")
            rows.append(row)
    missing = want - set(owner)
    if missing:
        raise UpstreamError(f"{step}/{tag}: {len(missing)} texts have no row (the first: {sorted(missing)[0]})")
    return rows, texts, runs
