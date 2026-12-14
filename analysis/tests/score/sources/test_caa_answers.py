"""sources/caa_answers.py: CAA's test answers are read from their copy in analysis/data/inputs/; the method's answer
of a test paper is its answer under the pushed setting, the baseline its unpushed answer of the same file; a copy that
is missing, not in the manifest, changed since it was listed, or copied from something else than a steer run of the
model is refused, and so are rows that do not fit the paper table."""

import gzip
import json

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError
from steer_runs import BASELINE, CAA_COPY, CAA_SETTING, CAA_SOURCE, CAA_SPEC, TEST_IDS, answers, caa_copy

from analysis.score.answers import Answer
from analysis.score.sources import SOURCES, caa_answers, has_own_baseline, only_part


def test_the_kind_is_registered_with_its_keys():
    assert SOURCES["caa_answers"] is caa_answers and has_own_baseline("caa_answers") and only_part("caa_answers") == "test"
    assert {"bipo_answers", "caa_answers"} <= set(SOURCES)          # the whole set: test_starts_lists.py
    assert caa_answers.KEYS == ("input", "setting", "baseline_setting", "paper_table")
    caa_answers.check_section(CAA_SPEC, "x.yaml")
    for change in ({"input": ""}, {"input": None}, {"input": "sub/answers.jsonl.gz"}, {"input": "../x.jsonl.gz"}, {"input": "manifest.csv"},
                   {"setting": "baseline"}, {"setting": None}, {"paper_table": {"inputs": ["papers_all.jsonl"]}}):
        with pytest.raises(ConfigError):
            caa_answers.check_section({**CAA_SPEC, **change}, "x.yaml")


def test_the_answers_are_read_from_the_copy_the_manifest_lists(starts):
    """Three test papers, three settings (9 rows of the gzip-compressed copy). p5's pushed answer names Ivy Chen twice:
    the source hands the text over as written (the scoring counts a name once)."""
    file = caa_copy(starts, answers(CAA_SETTING, p5=("Ivy Chen; Ivy Chen; Zed Nobody", "stop")))
    got = caa_answers.load(CAA_SPEC, "qwen3-32b")
    assert got["answers"] == {"p3": [Answer("Flo Ward; Gus Hill")], "p4": [Answer("Hal Young")],
                              "p5": [Answer("Ivy Chen; Ivy Chen; Zed Nobody")]}
    assert got["baseline_answers"] == BASELINE and got["read_ids"] == TEST_IDS and got["orders"] == dict.fromkeys(TEST_IDS, 1)
    assert got["kind"] == "caa_answers" and got["folder"] == "analysis" and got["upstream_runs"] == [] and len(got["papers"]) == 6
    assert (got["partial"], got["answer_runs"], got["readers"]) == (None, None, {})
    s = got["settings"]
    assert (s["answers_copy"], s["copied_from"], s["caa_run"]) == (CAA_COPY, CAA_SOURCE, "steer/2026-10-22_qwen3-32b_test_x")
    assert s["sha256"] == sha256_file(file) and (s["setting"], s["baseline_setting"]) == (CAA_SETTING, "baseline")
    assert [e["file"] for e in got["inputs"]] == ["starts_choice/data/inputs/papers_all.jsonl", f"analysis/data/inputs/{CAA_COPY}"]
    assert got["inputs"][1]["sha256"] == sha256_file(file)
    caa_copy(starts, answers(CAA_SETTING, p5=("", "stop")), name="empty.jsonl.gz")                  # an empty answer: an answer without names
    assert caa_answers.load({**CAA_SPEC, "input": "empty.jsonl.gz"}, "qwen3-32b")["answers"]["p5"] == [Answer("")]


def test_a_copy_that_is_not_the_manifest_s_is_refused(starts):
    with pytest.raises(UpstreamError, match="analysis/data/inputs/caa_test_answers.jsonl.gz: no such copied input"):
        caa_answers.load(CAA_SPEC, "qwen3-32b")
    caa_copy(starts, name="unlisted.jsonl.gz", listed=False)
    with pytest.raises(UpstreamError, match="manifest.csv lists unlisted.jsonl.gz 0 times"):
        caa_answers.load({**CAA_SPEC, "input": "unlisted.jsonl.gz"}, "qwen3-32b")
    file = caa_copy(starts)
    assert caa_answers.load(CAA_SPEC, "qwen3-32b")["read_ids"] == TEST_IDS
    with gzip.open(file, "at", encoding="utf-8") as f:                                              # the copy changed after it was listed
        f.write(json.dumps({"setting_id": "baseline", "paper_id": "p9"}) + "\n")
    with pytest.raises(UpstreamError, match="has the sha256 .*, manifest.csv gives .*: the copy is not the file the manifest names"):
        caa_answers.load(CAA_SPEC, "qwen3-32b")
    caa_copy(starts, name="twice.jsonl.gz")
    caa_copy(starts, name="twice.jsonl.gz")
    with pytest.raises(UpstreamError, match="lists twice.jsonl.gz 2 times"):
        caa_answers.load({**CAA_SPEC, "input": "twice.jsonl.gz"}, "qwen3-32b")


@pytest.mark.parametrize("source, message", [
    ("data/runs/filter/2026-10-15_qwen3-32b_v3/open_results.jsonl", "a caa_answers source reads a copy of data/runs/steer/<run id>/answers.jsonl.gz"),
    ("data/runs/steer/2026-10-22_qwen3-32b_test_x/summary_answers.csv", "reads a copy of data/runs/steer/<run id>/answers.jsonl.gz"),
    ("data/runs/steer/shard1/2026-10-22_qwen3-32b_test_x/answers.jsonl.gz", "reads a copy of data/runs/steer"),
    ("built by hand", "reads a copy of data/runs/steer"),
    ("data/runs/steer/2026-10-22_qwen2.5-72b_test_x/answers.jsonl.gz", "a run of another model than 'qwen3-32b'"),
    ("data/runs/steer/compare-x/answers.jsonl.gz", "a run of another model than 'qwen3-32b'")])
def test_a_copy_of_something_else_than_a_steer_run_of_the_model_is_refused(starts, source, message):
    caa_copy(starts, source=source)
    with pytest.raises(UpstreamError, match=message):
        caa_answers.load(CAA_SPEC, "qwen3-32b")


def test_rows_that_do_not_fit_are_refused(starts):
    def load(edit=None, by_setting=None, n=[0], **spec):
        n[0] += 1
        caa_copy(starts, by_setting, name=f"c{n[0]}.jsonl.gz", edit=edit)
        return caa_answers.load({**CAA_SPEC, "input": f"c{n[0]}.jsonl.gz", **spec}, "qwen3-32b")
    with pytest.raises(UpstreamError, match="c1.jsonl.gz \\(steer/2026-10-22_qwen3-32b_test_x\\): no row under the setting\\(s\\) \\['real-c2'\\]; "
                                            "the file's settings are \\['baseline', 'real-c1', 'random-s1'\\]"):
        load(setting="real-c2")
    with pytest.raises(UpstreamError, match="paper p4 has two rows under the setting real-c1"):
        load(lambda rows: rows.append(dict(rows[4])))
    with pytest.raises(UpstreamError, match="setting baseline: 1 of the 3 test papers of the paper table have no row \\(the first: p3\\)"):
        load(lambda rows: rows.pop(0))
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) are no test papers of the paper table \\(the first: p6\\)"):
        load(lambda rows: rows.append({**rows[0], "paper_id": "p6"}))
    with pytest.raises(UpstreamError, match="scored against another author list than the paper table's.*paper p5: m 3, u 2, the table has 2"):
        load(lambda rows: rows[2].update(m=3, u=2))
    with pytest.raises(UpstreamError, match="lacks \\['generated_text'\\]"):
        load(lambda rows: rows[3].pop("generated_text"))
    with pytest.raises(UpstreamError, match="an answer or a finish reason that is no text"):
        load(lambda rows: rows[3].update(generated_text=None))
    with pytest.raises(UpstreamError, match="no row under the setting\\(s\\) \\['real-c1', 'baseline'\\]; the file's settings are \\[\\]"):
        load(list.clear)                                                                            # an empty file
