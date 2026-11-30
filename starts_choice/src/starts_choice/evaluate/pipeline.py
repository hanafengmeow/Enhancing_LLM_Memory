"""The evaluate step (starts_choice/docs/designdoc.md), CPU only. PARKED since 2026-11-30: ``run_evaluate`` refuses.

Why. The answer step now stores raw rows only: every candidate, the distinct lists of each menu, and per menu four
written answers to a numbered question with their read-out; nothing is picked there. How the four answers of a menu
are read (they may disagree; an answer may not be a number) is decided after the first look at those rows (the user,
2026-11-30), and this step's run is written then. The run of the design before (one choice per pool, a primary row
fixed for the test part of split v3; never run on test) is in git: starts_choice/src/starts_choice/evaluate/pipeline.py
at commit 7957af0.

What stays and is tested, for that run: endpoints.py (one answer against the true authors, each copy of a duplicated
true author counted; what a pool reaches; the donor null), tables.py (the strata and the paired author-block
intervals) and results.py (the tables and their columns).
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.runs import RunConfigError

PARKED = ("the evaluate step is parked: the answer runs store raw rows (candidates, lists, four written answers a "
          "menu), and how the answers are read is decided after the first look at them (the user, 2026-11-30; "
          "starts_choice/docs/designdoc.md)")


def run_evaluate(exp_name: str | Path, tag: str | None = None) -> Path:
    """Refused (RunConfigError) until the read of the numbered questions is designed (module docstring)."""
    raise RunConfigError(PARKED)
