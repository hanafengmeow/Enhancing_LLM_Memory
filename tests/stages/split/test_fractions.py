"""The group fractions of a split from a label run (elm.stages.split.fractions): checked, and put in words."""

import pytest

from elm.common.config import ConfigError
from elm.stages.split import fractions


def test_the_group_fractions_are_checked():
    ok = fractions.check_group_fractions({"known": {"build": 0.5, "tune": 0.1, "test": 0.4}, "unknown": {"tune": 0.5, "test": 0.5}})
    assert ok["unknown"] == {"tune": 0.5, "test": 0.5}
    for bad in ({}, {"target": {"tune": 1.0}}, {"known": {"build": 0.5, "tune": 0.4}}, {"known": {"train": 1.0}},
                {"known": {"build": -0.5, "test": 1.5}}, {"known": {"build": 0.0}}, {"known": [0.5, 0.5]}, "all"):
        with pytest.raises(ConfigError, match="group_fractions"):
            fractions.check_group_fractions(bad)
    rule = fractions.part_rule(ok)
    assert rule["known"].startswith("build 50% / tune 10% / test 40% per citation bin") and rule["notsure"] == fractions.NO_PART
