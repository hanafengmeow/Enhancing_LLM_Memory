"""Source ``starts_lists``: the list question of the forced-starts experiment (starts_choice). The options of a paper
are author lists (a lists run); the model writes one option number in each order of the question; the method's answer
in an order is the author list behind the number it wrote, the empty answer where it wrote no number of the question
(starts_choice.evaluate.results.method_answers: the evaluate step's own reading). A paper that was not asked (fewer
than two options) answers with its one option, or with nothing.

The section of the experiment file: common/starts_rows.py's keys and ``lists_tag``, the tag of the lists run.

What ``load`` returns is what every source returns: ``{"kind", "folder", "papers" (every paper of the inputs: ids,
part, group, citation_bin, block_id, authors, and the stored greedy answer), "read_ids" (the papers of the shards read),
"answers": {paper: [answers.Answer, one an order]}, "orders": {paper: orders read}, "settings" (recorded in the run),
"upstream_runs", "inputs" (run.json entries), "papers_sha256", "answer_runs" (the answer runs the options were made
from, or None), "readers" (counts about the final_answer labels, {} without readers), "partial" (None for every paper
of the source, else what was read: here the shard numbers)}``.

Refused (besides common/starts_rows.py): no complete lists run of the tag, or two; a lists run of other input files;
choose runs about another lists run; a question that does not show exactly the paper's options; a paper with two
options or more and no question (starts_choice.choose.results.check_questions).
"""

from __future__ import annotations

from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError, run_ref
from starts_choice.choose.results import check_questions
from starts_choice.evaluate.results import method_answers
from starts_choice.lists.results import load_options, run_of_tag

from ...common import starts_rows
from ...common.experiment import reading
from ..answers import NO_READER, Answer

KIND = "starts_lists"
KEYS = (*starts_rows.KEYS, "lists_tag")
OPTIONS_STEP = "lists"
FINAL_ANSWER = NO_READER
COLUMNS = ("paper_id", "order", "generated_text", "n_options", "shown")     # what the written number's reading needs
OPTION_COLUMNS = ("option", "names")


def check_section(spec: dict, where: str) -> None:
    starts_rows.check_section(spec, where)
    if not isinstance(spec["lists_tag"], str) or not spec["lists_tag"].strip():
        raise ConfigError(f"{where}: lists_tag must be non-empty text")


def load(spec: dict, model: str) -> dict:
    rows = starts_rows.load_choose_rows(spec, model, OPTIONS_STEP, COLUMNS)
    with reading(spec["folder"]):
        lists_dir = run_of_tag(spec["lists_tag"], model)
        lists = load_options(lists_dir, OPTION_COLUMNS)
        lists_ref = run_ref(lists_dir)
    theirs = [e.get("sha256") for e in lists["card"].get("inputs") or []]
    if theirs != rows["papers_sha256"]:
        raise UpstreamError(f"{lists_ref}: its input files have the sha256 {[x[:8] if x else x for x in theirs]}, the input "
                            f"files read here {[x[:8] for x in rows['papers_sha256']]}")
    options, questions = lists["options"], rows["questions"]
    check_questions(lists_ref, rows, options, rows["papers_sha256"], rows["read_ids"])
    answers = {pid: [Answer(text) for text in method_answers(options.get(pid, []), questions.get(pid, []))] for pid in rows["read_ids"]}
    return {"kind": KIND, "folder": rows["folder"], "papers": rows["papers"], "read_ids": rows["read_ids"], "answers": answers,
            "orders": {pid: len(questions.get(pid, [])) for pid in rows["read_ids"]},
            "settings": {"choose_runs": rows["runs"], "lists_run": lists_ref, "reading": "the option behind the number the model wrote"},
            "upstream_runs": [*rows["runs"], lists_ref], "inputs": rows["inputs"], "papers_sha256": rows["papers_sha256"],
            "answer_runs": lists["card"]["settings"].get("answer_runs"), "readers": {}, "partial": starts_rows.partial_of(rows)}
