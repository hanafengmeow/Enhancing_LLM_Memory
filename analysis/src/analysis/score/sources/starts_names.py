"""Source ``starts_names``: the names question of the forced-starts experiment (starts_choice). The options of a paper
are name spellings (a people run); in each order of the question the model writes the names it is sure of, or "none";
the reply as written is the method's answer in that order (its finish reason tells a reply cut at the token limit).

A reply that holds more than "none" or one clean line of names (common.replies.needs_reader) is not read by a rule:
the readers' label (the final_answer run the section names by ``labels_tag``) gives the paragraph that is the model's
final answer, or "none" (the user, 2026-12-14). Paragraph k is scored as written; it counts as cut only when it is the
reply's last paragraph and the reply was cut. A reply in the readers' scope without a label, or with a label given for
another text (sha256), refuses the run: nothing falls back to a rule. Beside each label the rule that was proposed
first, "the last paragraph is the answer" (common.replies.last_paragraph), is evaluated only to count how often it
agrees with the readers.

A paper that was not asked (no name spelling to show) answers with nothing: one answer without names.

The section of the experiment file: common/starts_rows.py's keys and ``labels_tag``. ``load`` returns what
sources/starts_lists.py documents; ``readers``: {"labels_run", "read", "rule_agrees", "cut_before_final", "none",
"labels_unused"}.
"""

from __future__ import annotations

from shared_core.authorship.metrics.panel import CUT_OFF_REASON
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError, read_run_card, run_ref
from starts_choice.lists.results import complete_run_dir as lists_run_dir
from starts_choice.people.results import complete_run_dir as people_run_dir

from ...common import starts_rows
from ...common.experiment import reading
from ...common.replies import (LAST_PARAGRAPH_RULE, NONE, PARAGRAPH_RULE, SCOPE_RULE, last_paragraph, needs_reader, paragraphs,
                               text_sha256)
from ...final_answer.results import load_labels, run_of_tag
from ..answers import Answer

KIND = "starts_names"
KEYS = (*starts_rows.KEYS, "labels_tag")
OPTIONS_STEP = "people"
# The one kind that reads the readers' labels: the rule a run records (sources.final_answer_rule; the text every
# finished starts_names run recorded, byte for byte).
FINAL_ANSWER = f"decided by a reader's label (final_answer), never by a rule; scope: {SCOPE_RULE}; {PARAGRAPH_RULE}"


def check_section(spec: dict, where: str) -> None:
    starts_rows.check_section(spec, where)
    if not isinstance(spec["labels_tag"], str) or not spec["labels_tag"].strip():
        raise ConfigError(f"{where}: labels_tag must be non-empty text")


def labelled_answer(text: str, finish_reason: str, label: dict) -> Answer:
    """The answer of a reply a reader labelled: the labelled paragraph as written (cut only when it is the reply's last
    paragraph and the reply was cut), or no names for the label "none"."""
    parts = paragraphs(text)
    if label["final"] == NONE:
        chosen, finish = "", "stop"
    else:
        chosen = parts[label["final"] - 1]
        finish = finish_reason if label["final"] == len(parts) and finish_reason == CUT_OFF_REASON else "stop"
    return Answer(chosen, finish, read=True, rule_agrees=last_paragraph(text) == label["final"],
                  cut_before_final=label["cut_before_final"])


def answers_of(questions: dict[str, list[dict]], paper_ids: list[str], labels: dict[tuple[str, int], dict], labels_ref: str) -> dict:
    """``{paper: [Answer an order]}`` for ``paper_ids``; a paper without a question: one answer without names. Refused
    (UpstreamError): replies in the readers' scope without a label, or labelled for another text."""
    out, without, other = {}, [], []
    for pid in paper_ids:
        out[pid] = []
        for q in questions.get(pid, []):
            text, key = q["generated_text"], (pid, q["order"])
            if not needs_reader(text):
                out[pid].append(Answer(text, q["finish_reason"]))
            elif key not in labels:
                without.append(key)
            elif labels[key]["text_sha256"] != text_sha256(text) or labels[key]["n_paragraphs"] != len(paragraphs(text)):
                other.append(key)
            else:
                out[pid].append(labelled_answer(text, q["finish_reason"], labels[key]))
        if not questions.get(pid):
            out[pid] = [Answer("")]
    if without:
        raise UpstreamError(f"{len(without)} reply(ies) in the readers' scope have no label in {labels_ref} (the first: paper "
                            f"{without[0][0]}, order {without[0][1]}): export and label them first (final_answer); nothing "
                            "falls back to a rule")
    if other:
        raise UpstreamError(f"{len(other)} label(s) of {labels_ref} were given for another text than the reply read here (the "
                            f"first: paper {other[0][0]}, order {other[0][1]})")
    return out


def answer_runs_of(folder: str, options_run: str, papers_sha256: list[str]) -> list[str] | None:
    """The answer runs the names shown were made from: the people run the questions are about, the lists run it read,
    that run's answer runs. A people run of other input files is refused."""
    with reading(folder):
        people = read_run_card(people_run_dir(options_run))
        theirs = [e.get("sha256") for e in people.get("inputs") or []]
        if theirs != papers_sha256:
            raise UpstreamError(f"{options_run}: its input files have the sha256 {[x[:8] if x else x for x in theirs]}, the "
                                f"input files read here {[x[:8] for x in papers_sha256]}")
        return read_run_card(lists_run_dir(people["settings"]["lists_run"]))["settings"].get("answer_runs")


def load(spec: dict, model: str) -> dict:
    rows = starts_rows.load_choose_rows(spec, model, OPTIONS_STEP, starts_rows.REPLY_COLUMNS)
    labels_dir = run_of_tag(spec["labels_tag"], model)
    labels, labels_ref = load_labels(labels_dir), run_ref(labels_dir)
    theirs = labels["card"]["settings"]
    differ = sorted(k for k in ("folder", "choose_tag", "shards") if theirs.get(k) != spec[k]) + (["model"] if theirs.get("model") != model else [])
    if differ or theirs.get("scope_rule") != SCOPE_RULE:
        raise UpstreamError(f"{labels_ref} labels other replies than the ones read here, or by another scope: "
                            f"{differ or ['scope_rule']}")
    answers = answers_of(rows["questions"], rows["read_ids"], labels["labels"], labels_ref)
    flat = [a for pid in rows["read_ids"] for a in answers[pid]]
    read = [a for a in flat if a.read]
    keys = {(pid, q["order"]) for pid in rows["read_ids"] for q in rows["questions"].get(pid, [])}
    options_run = rows["settings"].get("options_run")
    readers = {"labels_run": labels_ref, "read": len(read), "rule_agrees": sum(a.rule_agrees for a in read),
               "cut_before_final": sum(a.cut_before_final for a in read), "none": sum(a.text == "" for a in read),
               "labels_unused": len(set(labels["labels"]) - keys)}
    return {"kind": KIND, "folder": rows["folder"], "papers": rows["papers"], "read_ids": rows["read_ids"], "answers": answers,
            "orders": {pid: len(rows["questions"].get(pid, [])) for pid in rows["read_ids"]},
            "settings": {"choose_runs": rows["runs"], "options_run": options_run, "labels_run": labels_ref,
                         "reading": "the reply as written; a reply in the readers' scope: the paragraph its label names",
                         "last_paragraph_rule": LAST_PARAGRAPH_RULE},
            "upstream_runs": [*rows["runs"], options_run, labels_ref], "inputs": rows["inputs"], "papers_sha256": rows["papers_sha256"],
            "answer_runs": answer_runs_of(rows["folder"], options_run, rows["papers_sha256"]), "readers": readers, "partial": starts_rows.partial_of(rows)}
