"""sources/bipo_answers.py: the method's answer of a test paper is its answer under the pushed setting of a BiPO test
run, the baseline its unpushed answer of the same run; a run that is not a complete, whole test answers run of the
model, whose answers file is not on disk or does not hold the rows its card recorded, and rows that do not fit the
paper table are refused."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from steer_runs import BASELINE, BIPO_RUN, BIPO_SETTING, BIPO_SPEC, TEST_IDS, answers, bipo_run

from analysis.score.answers import Answer
from analysis.score.sources import SOURCES, bipo_answers, has_own_baseline, only_part

REF = f"tune/{BIPO_RUN}"


def test_the_kind_is_registered_with_its_keys():
    assert SOURCES["bipo_answers"] is bipo_answers and has_own_baseline("bipo_answers") and only_part("bipo_answers") == "test"
    assert not has_own_baseline("starts_lists") and only_part("starts_names") is None
    assert bipo_answers.KEYS == ("folder", "answers_run", "setting", "baseline_setting", "paper_table")
    bipo_answers.check_section(BIPO_SPEC, "x.yaml")
    for change in ({"folder": "starts_choice"}, {"folder": "nowhere"}, {"folder": None}, {"answers_run": ""}, {"answers_run": 3},
                   {"setting": "baseline"}, {"baseline_setting": ""}, {"paper_table": {"folder": "starts_choice"}}):
        with pytest.raises(ConfigError):
            bipo_answers.check_section({**BIPO_SPEC, **change}, "x.yaml")


def test_the_answer_of_a_paper_is_its_answer_under_the_pushed_setting(starts):
    """Three test papers, three settings (9 rows). Pushed: p3 "Flo Ward; Gus Hill", p4 "Hal Young", p5 the empty
    answer; unpushed: p3 "Flo Ward", p4 a refusal, p5 "Ivy Chen; Jo Ki" cut at the token limit. The control's rows are
    not read."""
    ref = bipo_run(starts)
    got = bipo_answers.load(BIPO_SPEC, "qwen3-32b")
    assert got["answers"] == {"p3": [Answer("Flo Ward; Gus Hill")], "p4": [Answer("Hal Young")], "p5": [Answer("")]}
    assert got["baseline_answers"] == BASELINE and got["baseline_answers"]["p5"] == ("Ivy Chen; Jo Ki", "length")
    assert got["read_ids"] == TEST_IDS and got["orders"] == {"p3": 1, "p4": 1, "p5": 1} and len(got["papers"]) == 6
    assert got["kind"] == "bipo_answers" and got["folder"] == "bipo" and got["upstream_runs"] == [ref] == [REF]
    assert (got["partial"], got["answer_runs"], got["readers"]) == (None, None, {}) and got["papers_sha256"] == starts.sha
    s = got["settings"]
    assert (s["answers_run"], s["setting"], s["baseline_setting"], s["rows_in_file"]) == (REF, BIPO_SETTING, "baseline", 9)
    assert s["run"]["layer"] == 24 and s["run"]["train_run"] == "train/t" and "same job" in s["reading"]
    assert [e["file"] for e in got["inputs"]] == ["starts_choice/data/inputs/papers_all.jsonl"]
    cut = bipo_run(starts, answers(BIPO_SETTING, p5=("Ivy Chen; Jo Ki", "length")), name="2026-11-16_qwen3-32b_test-cut")
    assert bipo_answers.load({**BIPO_SPEC, "answers_run": cut}, "qwen3-32b")["answers"]["p5"] == [Answer("Ivy Chen; Jo Ki", "length")]


def test_another_setting_of_the_run_can_be_the_method(starts):
    bipo_run(starts)
    got = bipo_answers.load({**BIPO_SPEC, "setting": "random-s1"}, "qwen3-32b")                    # a control scored as the method
    assert got["answers"]["p3"] == [Answer("Zed Nobody")] and got["baseline_answers"] == BASELINE
    with pytest.raises(UpstreamError, match="tune/2026-11-16_qwen3-32b_test-x: no row under the setting\\(s\\) \\['bipo-ep20-m2'\\]; "
                                            "the file's settings are \\['baseline', 'bipo-ep20-m1', 'random-s1'\\]"):
        bipo_answers.load({**BIPO_SPEC, "setting": "bipo-ep20-m2"}, "qwen3-32b")
    with pytest.raises(UpstreamError, match="no row under the setting\\(s\\) \\['unpushed'\\]"):
        bipo_answers.load({**BIPO_SPEC, "baseline_setting": "unpushed"}, "qwen3-32b")


def test_a_run_that_is_not_a_whole_test_answers_run_of_the_model_is_refused(starts):
    def load(**run):
        name = f"2026-11-16_qwen3-32b_test-{len(list((starts.root / 'bipo').rglob('run.json')))}"
        return bipo_answers.load({**BIPO_SPEC, "answers_run": bipo_run(starts, name=name, **run)}, "qwen3-32b")
    assert load()["read_ids"] == TEST_IDS
    with pytest.raises(UpstreamError, match="no complete tune run there"):
        load(status="started")
    with pytest.raises(UpstreamError, match="no complete tune run there"):
        bipo_answers.load({**BIPO_SPEC, "answers_run": "tune/2026-11-16_qwen3-32b_nowhere"}, "qwen3-32b")
    with pytest.raises(UpstreamError, match="not a run of the tune step"):
        bipo_answers.load({**BIPO_SPEC, "answers_run": bipo_run(starts, step="train", name="2026-11-13_qwen3-32b_v")}, "qwen3-32b")
    with pytest.raises(UpstreamError, match="not a whole answers run of the tune step"):
        load(kind="summary")
    with pytest.raises(UpstreamError, match="not a whole answers run of the tune step"):
        load(shard={"k": 1, "n": 4})
    assert load(shard={"merged_from": 4})["read_ids"] == TEST_IDS                                  # the merged run of 4 shards is whole
    with pytest.raises(UpstreamError, match="was answered on the part 'tune'; a bipo_answers source reads a test run"):
        load(part="tune")
    with pytest.raises(UpstreamError, match="was answered by 'qwen2.5-72b', this run names 'qwen3-32b'"):
        load(model="qwen2.5-72b")


def test_an_answers_file_that_is_not_on_disk_is_refused_and_nothing_is_fetched(starts):
    """git keeps a run's card; its answers.jsonl lives on Hugging Face. bipo's loader reads a missing file as no rows:
    the source refuses it by name instead, and says how to fetch it."""
    ref = bipo_run(starts, with_file=False)
    with pytest.raises(UpstreamError, match="tune/2026-11-16_qwen3-32b_test-x: its answers.jsonl is not on disk .*nothing is "
                                            "fetched here.*core/scripts/fetch.py --experiment bipo --runs " + ref):
        bipo_answers.load(BIPO_SPEC, "qwen3-32b")
    cut = bipo_run(starts, name="2026-11-16_qwen3-32b_test-short", written=22)
    with pytest.raises(UpstreamError, match="answers.jsonl holds 9 rows, the run's card recorded 22"):
        bipo_answers.load({**BIPO_SPEC, "answers_run": cut}, "qwen3-32b")
    empty = bipo_run(starts, name="2026-11-16_qwen3-32b_test-empty", edit=list.clear, written=9)
    with pytest.raises(UpstreamError, match="answers.jsonl holds 0 rows, the run's card recorded 9"):
        bipo_answers.load({**BIPO_SPEC, "answers_run": empty}, "qwen3-32b")


def test_rows_that_do_not_fit_are_refused(starts):
    def load(edit, n=[0]):
        n[0] += 1
        return bipo_answers.load({**BIPO_SPEC, "answers_run": bipo_run(starts, name=f"2026-11-16_qwen3-32b_test-e{n[0]}", edit=edit)}, "qwen3-32b")
    with pytest.raises(UpstreamError, match="paper p3 has two rows under the setting baseline"):
        load(lambda rows: rows.append(dict(rows[0])))
    with pytest.raises(UpstreamError, match="setting bipo-ep20-m1: 1 of the 3 test papers of the paper table have no row \\(the first: p5\\)"):
        load(lambda rows: rows.pop(5))
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) are no test papers of the paper table \\(the first: p1\\)"):
        load(lambda rows: rows.append({**rows[0], "paper_id": "p1"}))
    with pytest.raises(UpstreamError, match="give their paper another group / block_id / citation_bin than the paper table"):
        load(lambda rows: rows[0].update(block_id=77))
    with pytest.raises(UpstreamError, match="scored against another author list than the paper table's.*paper p3: m 0, u 3, the table has 2"):
        load(lambda rows: rows[0].update(u=3))
    with pytest.raises(UpstreamError, match="lacks \\['finish_reason'\\]"):
        load(lambda rows: rows[0].pop("finish_reason"))
    with pytest.raises(UpstreamError, match="an answer or a finish reason that is no text \\(the first: paper p3\\)"):
        load(lambda rows: rows[0].update(text=None))
