"""Ways to build a steering vector: one file per method, registered here.

Contrast methods give one diff per build paper (collected by ../diffs.py) and
are aggregated by aggregation.py; the random control (random_control.py) is
built from the aggregated vectors. A new method is one new file plus one line below.
"""

from __future__ import annotations

from ....authorship.distractors import RANDOM_FIELD, SAME_FIELD_SWAP
from . import mc_contrast, open_names

# name -> (module, options of that module's diff_function)
# CAA (contrastive activation addition): the 2-option MC contrasts. They are the default methods.
CAA_METHODS = {
    "one_swap": (mc_contrast, {"distractor": SAME_FIELD_SWAP}),   # 2-option MC, false list = ONE name swapped
    "all_swap": (mc_contrast, {"distractor": RANDOM_FIELD}),      # 2-option MC, false list = EVERY name swapped
}
# Not CAA: built only when named on purpose, and never in the same run as CAA.
OTHER_METHODS = {
    open_names.NAME: (open_names, {}),                            # contrast B: matched minus made-up names
}
CONTRAST_METHODS = {**CAA_METHODS, **OTHER_METHODS}
# The only control, built in every run from the aggregated vectors: random_control.py (random vectors
# with the norm of the first mean vector). No registry line: it is not a contrast method.

# Run folders: a CAA run (its CAA methods plus the controls built against them) goes to
# data/runs/vectors/caa/; a run of a non-CAA method to data/runs/vectors/<that method>/
# (e.g. data/runs/vectors/open_names/). CAA and contrast B never share a folder.
CAA_GROUP = "caa"


def run_group(variants: list[str]) -> str:
    """The method folder of a vectors run under data/runs/vectors/ (after check_variants)."""
    other = [v for v in variants if v in OTHER_METHODS]
    return other[0] if other else CAA_GROUP


def check_variants(variants: list[str]) -> list[str]:
    """Stop on an unknown method, or on CAA mixed with a non-CAA method in one run."""
    bad = [v for v in variants if v not in CONTRAST_METHODS]
    if bad:
        raise SystemExit(f"unknown variants {bad}; choose from {tuple(CONTRAST_METHODS)}")
    other = [v for v in variants if v in OTHER_METHODS]
    if other and len(other) < len(variants):
        raise SystemExit(f"{other} is not CAA and cannot share a run with the CAA methods {tuple(CAA_METHODS)}; "
                         f"build it in its own run: --variants {' '.join(other)}")
    if len(other) > 1:
        raise SystemExit(f"one non-CAA method per run, got {other}")
    return list(variants)


def is_caa_or_control(vector_name: str) -> bool:
    """False for the vectors of a non-CAA method (``open_names_mean`` ...), True otherwise."""
    return not any(vector_name.startswith(f"{m}_") for m in OTHER_METHODS)


def diff_function(name: str, model, tokenizer, answers: dict[str, str] | None = None):
    """``(paper -> diff or None, position description)`` of one contrast method."""
    module, options = CONTRAST_METHODS[name]
    return module.diff_function(model, tokenizer, answers, **options), module.POSITION
