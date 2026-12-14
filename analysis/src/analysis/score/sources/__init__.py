"""The kinds of source a score run reads, one module a kind (README.md, "Sources"). A module names its KIND, the KEYS
of its section in the experiment file, ``check_section`` (its values) and ``load`` (the papers and each paper's
answers); adding a kind is one new module and one line of SOURCES, and changes no other."""

from . import starts_lists, starts_names
from . import bipo_answers, caa_answers                    # the steering experiments' test runs

SOURCES = {m.KIND: m for m in (starts_lists, starts_names)}
SOURCES |= {m.KIND: m for m in (bipo_answers, caa_answers)}


def has_own_baseline(kind: str) -> bool:
    """True for a kind whose ``load`` hands over the baseline as well (``baseline_answers``: the unpushed answers of the
    same answers run; its module says ``OWN_BASELINE = True``): its baseline kind is ``same_run`` and no other."""
    return bool(getattr(SOURCES[kind], "OWN_BASELINE", False))


def only_part(kind: str) -> str | None:
    """The one part of split v3 a kind's runs hold (its module's ``PART``: the steering test runs answered the test
    part alone), None for a kind that reads every paper: the experiment file's ``papers`` must name that part."""
    return getattr(SOURCES[kind], "PART", None)
