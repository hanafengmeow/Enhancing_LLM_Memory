"""Ways to build a steering vector: one file per method, registered here (plan v3, section 6.1).

A method gives, per paper, a *contrast*: the state in which the model is right (``pos``) and the state in
which it is wrong (``neg``), each ``[n_layers, d]``, read at the positions the method names. Its
difference ``diff = DIFF_SCALE * (pos - neg)`` is one paper's vote; ../diffs.py collects the votes
of the build papers (resumably) and aggregation.py turns them into vectors. Every method module has
``NAME`` (the method's name in settings and manifests), ``GROUP`` (its folder under data/runs/vectors/),
``POSITION`` (which tokens are read, in words), ``DIFF_SCALE``, ``contrast(model, tokenizer, paper,
item)`` and ``contrast_function(model, tokenizer, items)``. A new method is one new file plus one line
below; a run holds one method.
"""

from __future__ import annotations

from . import mc_contrast, open_answer, open_names

# The methods of plan v3: C1 = CAA (the 2-option multiple-choice contrast), C2 = the open-answer contrast.
METHODS = {
    mc_contrast.NAME: mc_contrast,     # c1 -> data/runs/vectors/caa/
    open_answer.NAME: open_answer,     # c2 -> data/runs/vectors/open_answer/
}
# C3 (states before true vs made-up names in the model's own answers, "contrast B" / "our ITI"): parked
# (docs/discussions/iti/); importable, never default, built only when named on purpose.
PARKED = {open_names.NAME: open_names}
ALL_METHODS = {**METHODS, **PARKED}


def method_module(name: str):
    """The module of a method name (``c1``, ``c2``; the parked ``open_names`` only when named)."""
    if name not in ALL_METHODS:
        raise ValueError(f"unknown vector method {name!r}; choose from {tuple(METHODS)} (parked: {tuple(PARKED)})")
    return ALL_METHODS[name]


def run_group(name: str) -> str:
    """The folder of a method's runs under data/runs/vectors/ (``caa`` for c1, ``open_answer`` for c2)."""
    return method_module(name).GROUP
