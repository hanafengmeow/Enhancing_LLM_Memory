"""The kinds of source a score run reads, one module a kind (README.md, "Sources"). A module names its KIND, the KEYS
of its section in the experiment file, ``check_section`` (its values) and ``load`` (the papers and each paper's
answers); adding a kind is one new module and one line of SOURCES, and changes no other."""

from . import starts_lists, starts_names

SOURCES = {m.KIND: m for m in (starts_lists, starts_names)}
