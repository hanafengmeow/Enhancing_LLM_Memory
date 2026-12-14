"""The rows of starts_choice's choose runs as an analysis reads them (the score and final_answer analyses): the input
files' papers and the shard runs of one tag, read through starts_choice's own results loaders inside ``reading``, as a
stream and cut down to the columns the analysis names, so the token lists a row carries (token_ids, token_logps: up to
512 numbers each a reply of the names question) are never held for a whole run (the real runs execute on a cluster CPU
node; the user, 2026-12-14).

The section of an experiment file that names them (KEYS, every key required):

    folder        the experiment folder read (starts_choice)
    inputs        its input files (data/inputs/), in the order the answer runs read them: the papers' order, the shards
    choose_tag    the tag of the choose runs: <date>_<model>_<choose_tag>-s<i>of<shards>, whatever their dates
    shards        N, the shards of that run
    read_shards   all, or the list of shard numbers to read. A run of N shards is complete only when all N are there:
                  ``all`` refuses a missing or unfinished shard; a list reads those shards alone, and whoever writes a
                  run from them says so (its settings and README: a partial set is never scored silently)

Refused before anything is returned (UpstreamError, ConfigError): a shard missing, incomplete or present twice (two
dates: the complete folder is read, a started one beside it is listed as ignored; a smoke folder of another total such
as -s215of455, or of a longer tag such as -p2-s3of45, is never a shard: starts_choice.common.tagged_runs); shards whose
settings differ; a shard whose papers are not its share of the inputs; choose runs of another model, of other input
files (sha256), or about another kind of options than the caller expects.
"""

from __future__ import annotations

from shared_core.common.config import ConfigError, path
from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError, file_entry
from shared_core.common.shards import take_shard
from starts_choice.answer.results import load_inputs
from starts_choice.choose.results import load_shards

from .experiment import reading, sibling_folder

KEYS = ("folder", "inputs", "choose_tag", "shards", "read_shards")
ALL = "all"
PAPER_FIELDS = ("paper_id", "part", "group", "citation_bin", "block_id", "greedy_text", "greedy_finish")   # + authors
REPLY_COLUMNS = ("paper_id", "order", "generated_text", "finish_reason")      # what a reader of the written answer keeps


def check_section(spec: dict, where: str) -> None:
    """Refuse (ConfigError) a section whose values do not fit (module docstring); the keys are checked by the caller
    (common.experiment.load_section)."""
    sibling_folder(spec["folder"])
    files = spec["inputs"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{where}: inputs must be a list of different file names of the folder's data/inputs/")
    if not isinstance(spec["choose_tag"], str) or not spec["choose_tag"].strip():
        raise ConfigError(f"{where}: choose_tag must be non-empty text")
    n = spec["shards"]
    if type(n) is not int or n < 1:
        raise ConfigError(f"{where}: shards must be a whole number, at least 1")
    read = spec["read_shards"]
    named = isinstance(read, list) and read and all(type(i) is int and 1 <= i <= n for i in read) and len(set(read)) == len(read)
    if read != ALL and not named:
        raise ConfigError(f"{where}: read_shards is '{ALL}' or a list of different shard numbers of 1..{n}")


def load_choose_rows(spec: dict, model: str, options_step: str, columns: tuple[str, ...]) -> dict:
    """The papers and the choose rows a section names (``check_section`` first): ``{"folder", "papers": every paper of
    the input files in their order (PAPER_FIELDS and ``authors``, the true authors), "read_ids": the papers of the
    shards read, in that order, "questions": {paper: its rows in the order of their orders, cut down to ``columns``;
    no entry for a paper that was not asked}, "runs": the shard runs read, "ignored": unfinished folders beside them,
    "settings": the settings the shards share, "inputs": the input files' run.json entries, "papers_sha256",
    "read_shards"}``. ``options_step``: what the questions must be about (lists: the list question; people: the names
    question)."""
    only = None if spec["read_shards"] == ALL else list(spec["read_shards"])
    with reading(spec["folder"]):
        files = [path("data") / "inputs" / f for f in spec["inputs"]]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise ConfigError(f"input files missing: {missing}")
        papers = [{**{k: p[k] for k in PAPER_FIELDS}, "authors": list(p["gold"]["authors"])} for p in load_inputs(files)]
        entries, sha = [file_entry(f) for f in files], [sha256_file(f) for f in files]
        ids = [p["paper_id"] for p in papers]
        choose = load_shards(spec["choose_tag"], spec["shards"], model, ids, columns=columns, only=only)
    s = choose["settings"]
    if s.get("model") != model:
        raise UpstreamError(f"the choose runs tagged {spec['choose_tag']} were made with {s.get('model')!r}, this run names {model!r}")
    if s.get("papers_sha256") != sha:
        raise UpstreamError(f"the choose runs read input files with the sha256 {[x[:8] for x in s.get('papers_sha256') or []]}, "
                            f"the input files read here have {[x[:8] for x in sha]}")
    if s.get("options_step") != options_step:
        raise UpstreamError(f"the choose runs tagged {spec['choose_tag']} ask about a {s.get('options_step')} run, a "
                            f"{options_step} run's options are read here")
    if only is None:
        read_ids = ids
    else:
        mine = {pid for i in only for pid in take_shard(ids, None if spec["shards"] == 1 else (i, spec["shards"]))}
        read_ids = [pid for pid in ids if pid in mine]
    return {"folder": spec["folder"], "papers": papers, "read_ids": read_ids, "questions": choose["questions"], "runs": choose["runs"],
            "ignored": choose["ignored"], "settings": s, "inputs": entries, "papers_sha256": sha, "read_shards": spec["read_shards"]}


def partial_of(rows: dict) -> list[int] | None:
    """None when ``rows`` (``load_choose_rows``) hold every shard of the run, else the shard numbers read: what a run
    written from them records and says in its README."""
    return None if rows["read_shards"] == ALL else list(rows["read_shards"])
