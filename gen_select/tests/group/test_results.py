"""results.py: iter_groups refuses a run of another step."""

import pytest

from gen_select.group.results import iter_groups
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card


def test_a_run_of_another_step_is_refused():
    d = runs_dir("sample") / "not-a-group-run"
    d.mkdir(parents=True)
    (d / "groups.jsonl").write_text("{}\n", encoding="utf-8")
    write_run_card(d, status="complete")
    with pytest.raises(UpstreamError):
        list(iter_groups("sample/not-a-group-run"))
