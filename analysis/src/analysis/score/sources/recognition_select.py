"""Source ``recognition_select``: a select run of the papers' recognition (starts_choice.select: schemes A and B, or
the same-pool frequency control) read as a method's answer. Per paper the select run holds the candidate ids it
selected from the pool (a people run: one candidate = one name spelling), their spellings and the text an adapter
serialised from them (the spellings in option order, joined by the people run's NAME_SEPARATOR); that text is the
paper's one answer (orders 1), read and scored like every other method's (answers.read_names, score_answer; built by
code, no reader). A paper with nothing selected answers with nothing: no names.

The reading is checked against the selection position by position (design 7.3): the text read must give as many names
as candidates were selected; a name dropped (an item "none"), merged with the one before (the same name once) or split
in two refuses the run and names the paper and the candidate. A name read with another text (a final apostrophe the
reader removes, "Daniel Kral'" -> "Daniel Kral"; "Moss, Kay" -> "Kay Moss") is allowed and recorded in
``settings["changed_texts"]`` (paper_id, candidate, raw, read: the keys of the select run's own record).

The section of the experiment file (KEYS, every key required): the paper table's keys (``folder``: starts_choice,
``inputs``), ``select_run`` (the exact reference select/<date>_<model>_<tag>, or null in the one experiment file for
every model: the command line's --select-run names it, and a run without one is refused) and ``pools`` ({model: [the
people runs the recognize step binds for it]}, design section 8): the select run must be of the run's model and of
one of that model's pools. One file serves every model (the command line's --model; the baseline by model:
pipeline.py).

Also refused (UpstreamError): a select run that is not complete, of another model, of a pool not named for the model,
or of other input files (sha256); a paper of the table without a prediction, or a prediction of a paper not in the
table; a prediction of another part or author block than the table's; selected ids not each once in option order, or not as many as
their spellings; a text that is not the spellings joined.

TRANSITIONS: a run of this source also writes, per paper, the gold rows its answer and the greedy answer match and the
retained, recovered and lost rows (pipeline.py, results.TRANSITION_COLUMNS), with ``gold_flags`` of its true list.
"""

from __future__ import annotations

from shared_core.authorship.names import initial_surname
from shared_core.common.config import ConfigError, model_spec
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug
from starts_choice.people.results import NAME_SEPARATOR
from starts_choice.select.results import load_predictions

from ...common.experiment import reading
from ...common.paper_table import TABLE_KEYS, check_table_keys, load_paper_table
from ..answers import NO_READER, Answer, read_names
from .starts_names import answer_runs_of

KIND = "recognition_select"
KEYS = (*TABLE_KEYS, "select_run", "pools")
FINAL_ANSWER = NO_READER
TRANSITIONS = True                                 # the extra output of retained, recovered and lost gold rows
SELECT_STEP, POOL_STEP = "select", "people"
FINISH = "stop"                                    # the answer is built by code, never cut
READING = (f"the selected spellings in option order, joined by {NAME_SEPARATOR!r}, read by the score's name reader as "
           "every method's answer; a paper with nothing selected has no names")


def _ref_of(value, step: str) -> bool:
    return isinstance(value, str) and value.startswith(f"{step}/") and len(value) > len(step) + 1


def check_section(spec: dict, where: str) -> None:
    """Refuse (ConfigError) a section whose values do not fit (module docstring); the keys are checked by the caller."""
    check_table_keys(spec, where)
    if spec["select_run"] is not None and not _ref_of(spec["select_run"], SELECT_STEP):
        raise ConfigError(f"{where}: select_run is null or a run reference {SELECT_STEP}/<date>_<model>_<tag>")
    pools = spec["pools"]
    if not isinstance(pools, dict) or not pools:
        raise ConfigError(f"{where}: pools is a mapping {{model: [people runs]}}")
    for model, refs in pools.items():
        model_spec(model)                                                  # a key of models.yaml, else ConfigError
        if not (isinstance(refs, list) and refs and all(_ref_of(r, POOL_STEP) for r in refs) and len(set(refs)) == len(refs)):
            raise ConfigError(f"{where}: pools of {model} must be a list of different run references {POOL_STEP}/<run>")


def run_tag(spec: dict, model: str, tag: str) -> str:
    """The run's tag: the experiment's tag and the select run's own (select/<date>_<model slug>_<own>, the slug as every
    run folder writes it: shared_core.common.runs.model_slug), so the runs of one experiment file over several select
    runs never share a folder. Worked example: tag "recognition-v1", select run
    select/2026-12-17_qwen3-32b_binary-k8-v1 -> "recognition-v1-binary-k8-v1"."""
    ref = spec["select_run"]
    marker = f"_{model_slug(model)}_"
    if ref is None or marker not in ref:
        raise ConfigError(f"the select run {ref!r} is not named, or not of {model}")
    return f"{tag}-{ref.split(marker, 1)[1]}"


def gold_flags(authors: list[str]) -> dict:
    """The flags of a true list whose rows the scorer may assign either way (design 7.4): ``gold_repeated``, a string
    held twice or more; ``gold_same_initial``, two different strings with one surname and first initial. Worked
    examples: ["Ann Lee", "Bo Park", "Ann Lee"] -> repeated; ["Flo Ward", "Fay Ward"] -> same initial (F. Ward)."""
    keys: dict[str, set[str]] = {}
    for a in set(authors):
        keys.setdefault(initial_surname(a), set()).add(a)
    return {"gold_repeated": len(set(authors)) < len(authors), "gold_same_initial": any(len(v) > 1 for v in keys.values())}


def _checked(pid: str, pred: dict, part: tuple) -> list[tuple[int, str, str]]:
    """(candidate, spelling, text read) per selected candidate of one paper; UpstreamError when it does not fit.
    ``part``: the paper table's (part, block_id)."""
    ids, names = pred["selected"], pred["names"]
    if (pred["part"], pred["block_id"]) != part:
        raise UpstreamError(f"paper {pid}: the select run gives the part and author block {(pred['part'], pred['block_id'])}, "
                            f"the paper table {part}")
    if len(ids) != len(names):
        raise UpstreamError(f"paper {pid}: {len(ids)} candidates selected, {len(names)} spellings")
    if ids != sorted(set(ids)):
        raise UpstreamError(f"paper {pid}: the selected candidates {ids} are not each once in option order")
    if pred["text"] != NAME_SEPARATOR.join(names):
        raise UpstreamError(f"paper {pid}: the text {pred['text']!r} is not its spellings joined by {NAME_SEPARATOR!r}")
    read = read_names(pred["text"], FINISH)
    if len(read) != len(names):
        bad = next(i for i in range(len(names)) if len(read_names(NAME_SEPARATOR.join(names[:i + 1]), FINISH)) != i + 1)
        raise UpstreamError(f"paper {pid}: candidate {ids[bad]} ({names[bad]!r}) is dropped, merged or split when the answer "
                            f"is read: {len(names)} candidates selected, {len(read)} names read")
    return list(zip(ids, names, read))


def load(spec: dict, model: str) -> dict:
    if spec["select_run"] is None:
        raise ConfigError("source: select_run is not named: pass --select-run <select run>")
    pools = spec["pools"].get(model)
    if pools is None:
        raise ConfigError(f"source: pools names no pool of {model}")
    table = load_paper_table(spec["folder"], spec["inputs"])
    with reading(spec["folder"]):
        got = load_predictions(spec["select_run"])
    card, ref = got["card"], spec["select_run"]
    s = card.get("settings") or {}
    if card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: not a complete run")
    if s.get("model") != model:
        raise UpstreamError(f"{ref} was made with {s.get('model')!r}, this run names {model!r}")
    if s.get("pool_run") not in pools:
        raise UpstreamError(f"{ref} selected from the pool {s.get('pool_run')!r}, not one of the pools of {model}: {pools}")
    if s.get("papers_sha256") != table["sha256"]:
        raise UpstreamError(f"{ref} read input files with the sha256 {[x[:8] for x in s.get('papers_sha256') or []]}, the input "
                            f"files read here have {[x[:8] for x in table['sha256']]}")
    papers, preds = table["papers"], got["predictions"]
    ids = [p["paper_id"] for p in papers]
    missing, extra = [i for i in ids if i not in preds], sorted(set(preds) - set(ids))
    if missing or extra:
        raise UpstreamError(f"{ref}: papers of the table without a prediction {missing[:5]}, predictions of papers not in the "
                            f"table {extra[:5]}")
    answers, changed = {}, []
    for p in papers:
        pid = p["paper_id"]
        for candidate, text, read in _checked(pid, preds[pid], (p["part"], p["block_id"])):
            if read != text:
                changed.append({"paper_id": pid, "candidate": candidate, "raw": text, "read": read})
        answers[pid] = [Answer(preds[pid]["text"], FINISH)]
    pool = s["pool_run"]
    return {"kind": KIND, "folder": spec["folder"], "papers": papers, "read_ids": ids, "answers": answers, "orders": dict.fromkeys(ids, 1),
            "settings": {"select_run": ref, "pool_run": pool, "reading": READING, "changed_texts": changed},
            "upstream_runs": [ref, pool], "inputs": table["inputs"], "papers_sha256": table["sha256"],
            "answer_runs": answer_runs_of(spec["folder"], pool, table["sha256"]), "readers": {}, "partial": None}
