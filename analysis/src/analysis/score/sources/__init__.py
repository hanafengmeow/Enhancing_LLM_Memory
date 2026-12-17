"""The kinds of source a score run reads, one module a kind (README.md, "Sources"). A module names its KIND, the KEYS
of its section in the experiment file, ``check_section`` (its values), ``load`` (the papers and each paper's answers)
and FINAL_ANSWER (how the final answer of a reply is decided: by a reader's label, or answers.NO_READER); adding a
kind is one new module and one line of SOURCES, and changes no other."""

from . import bipo_answers, caa_answers, gen_select_lists, gen_select_names, starts_lists, starts_names, starts_pool
from . import recognition_select

SOURCES = {m.KIND: m for m in (starts_lists, starts_names, starts_pool, gen_select_lists, gen_select_names, bipo_answers, caa_answers,
                                recognition_select)}


def has_own_baseline(kind: str) -> bool:
    """True for a kind whose ``load`` hands over the baseline as well (``baseline_answers``: the unpushed answers of the
    same answers run; its module says ``OWN_BASELINE = True``): its baseline kind is ``same_run`` and no other."""
    return bool(getattr(SOURCES[kind], "OWN_BASELINE", False))


def only_part(kind: str) -> str | None:
    """The one part of split v3 a kind's runs hold (its module's ``PART``: the steering test runs answered the test
    part alone), None for a kind that reads every paper: the experiment file's ``papers`` must name that part."""
    return getattr(SOURCES[kind], "PART", None)


def final_answer_rule(kind: str) -> str:
    """What a run of a kind records as its rule "final answer" (its module's FINAL_ANSWER, which every module states:
    no default here): the readers' labels with their scope for the one kind that reads them (starts_names),
    answers.NO_READER for a kind whose answers are all read as written."""
    return SOURCES[kind].FINAL_ANSWER
