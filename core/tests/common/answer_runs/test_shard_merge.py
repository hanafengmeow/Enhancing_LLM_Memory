"""shared_core.common.answer_runs.shard_merge (copied from gen_select/src/gen_select/common/shards.py, 2026-11-13;
gen_select's own test runs its sample step on the tiny model, which core cannot import, so these build the shard runs by
hand): two
shards merge into one run holding every paper once, in paper order, with the shard runs named; a missing shard, a
shard with other settings and a folder of an unsharded run of the same tag are refused; a finished merge is not
redone."""

import json
import shutil

import pytest

from shared_core.common import runs
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.answer_runs.shard_merge import check_shard_count, merge_shards
from shared_core.common.shards import SHARD_FIELD, SHARDS_FIELD, shard_dir
from shared_core.llm.loading import IDENTITY_KEYS

PAPERS = [{"paper_id": p} for p in ("a", "b", "c", "d", "e")]
SETTINGS = {"model": "qwen3-32b", "papers_file": "x/data/inputs/papers.csv", "batch_size": 2, "n_samples": 2}
IDENTITY = dict.fromkeys(IDENTITY_KEYS, "id")
OUT = "samples.jsonl"


def _readme(card):
    return f"# {card['run_id']}\n"


def _shard(run_dir, k, n, settings=SETTINGS, papers=PAPERS, status=runs.COMPLETE):
    """Shard K of N written as the step writes it: papers K, K+N, ...; two rows a paper; run.json with the shard."""
    d = shard_dir(run_dir, k, n)
    d.mkdir(parents=True)
    rows = [{"paper_id": p["paper_id"], "sample_index": j} for p in papers[k - 1::n] for j in range(2)]
    (d / OUT).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / runs.RUN_CARD).write_text(json.dumps({"run_id": d.name, "status": status,
                                               "settings": {**settings, SHARD_FIELD: {"k": k, "n": n}, **IDENTITY}}),
                                   encoding="utf-8")


@pytest.fixture()
def run_dir(core_data_root, tmp_dir, request):
    """The merged run's folder as the caller makes it (runs.new_run_dir), one tag per test; and a papers file."""
    papers = tmp_dir / "papers.csv"
    papers.write_text("paper_id\n", encoding="utf-8")
    return runs.new_run_dir("sample", "qwen3-32b", request.node.name.replace("_", "-"), "2026-11-13"), papers


def test_two_shards_merge_into_one_run_in_paper_order(run_dir):
    d, papers = run_dir
    for k in (1, 2):
        _shard(d, k, 2)
    out = merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme)
    rows = list(iter_jsonl_resume(out / OUT))
    assert [r["paper_id"] for r in rows] == ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]
    card = runs.read_run_card(out)
    assert card["status"] == runs.COMPLETE and card["settings"][SHARD_FIELD] == {"merged_from": 2}
    assert card[SHARDS_FIELD] == [runs.run_ref(shard_dir(d, k, 2)) for k in (1, 2)]
    assert {k: card["settings"][k] for k in IDENTITY_KEYS} == IDENTITY and (out / "README.md").is_file()
    before = (out / OUT).read_bytes()
    assert merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme) == out   # nothing to do
    assert (out / OUT).read_bytes() == before


def test_a_missing_or_unfinished_shard_or_one_with_other_settings_is_refused(run_dir):
    d, papers = run_dir
    _shard(d, 1, 2)
    with pytest.raises(runs.UpstreamError, match="missing"):
        merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme)
    _shard(d, 2, 2, status=runs.STARTED)
    with pytest.raises(runs.UpstreamError, match="not complete"):
        merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme)
    shutil.rmtree(shard_dir(d, 2, 2))
    _shard(d, 2, 2, settings={**SETTINGS, "batch_size": 3})
    with pytest.raises(runs.UpstreamError, match="other settings"):
        merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme)
    with pytest.raises(runs.RunConfigError, match="at least 2"):
        merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 1, 2, OUT, False, _readme)
    assert not (d / OUT).exists()


def test_a_merge_never_writes_into_an_unsharded_run_of_the_same_tag(run_dir):
    d, papers = run_dir
    for k in (1, 2):
        _shard(d, k, 2)
    unsharded = {"run_id": d.name, "status": runs.COMPLETE, "settings": {**SETTINGS, SHARD_FIELD: None, **IDENTITY}}
    (d / runs.RUN_CARD).write_text(json.dumps(unsharded), encoding="utf-8")
    with pytest.raises(runs.RunConfigError):
        merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme)
    assert not (d / OUT).exists()


def test_a_merge_never_writes_into_an_unsharded_run_in_progress(run_dir):
    """An unsharded run of the same tag that was stopped while it was written (run.json "started", its rows in part):
    the merge refuses it and changes nothing of it."""
    d, papers = run_dir
    for k in (1, 2):
        _shard(d, k, 2)
    live = {"run_id": d.name, "status": runs.STARTED, "settings": {**SETTINGS, SHARD_FIELD: None, **IDENTITY}}
    (d / runs.RUN_CARD).write_text(json.dumps(live), encoding="utf-8")
    (d / OUT).write_text('{"paper_id": "a", "sample_index": 0}\n', encoding="utf-8")
    before = {f.name: f.read_bytes() for f in d.iterdir()}
    with pytest.raises(runs.RunConfigError):
        merge_shards("sample", d, SETTINGS, PAPERS, papers, None, 2, 2, OUT, False, _readme)
    assert {f.name: f.read_bytes() for f in d.iterdir()} == before


@pytest.mark.parametrize("papers_given", [PAPERS[:3], PAPERS + [{"paper_id": "f"}]], ids=["fewer", "more"])
def test_a_paper_list_that_does_not_fit_the_shards_rows_is_refused_before_anything_is_written(run_dir, papers_given):
    """Review of 2026-11-13, P2: the caller passes the papers; with 3 of the 5 the rows of d and e were dropped and the
    run completed (expected = written = 6); with an extra paper the merge stopped on a KeyError, run.json "started"."""
    d, papers = run_dir
    for k in (1, 2):
        _shard(d, k, 2)
    with pytest.raises(runs.UpstreamError, match="not the one the shards were run on"):
        merge_shards("sample", d, SETTINGS, papers_given, papers, None, 2, 2, OUT, False, _readme)
    assert runs.read_run_card(d) is None and not (d / OUT).exists()


def test_the_shard_count_is_checked_before_the_folder_is_made():
    for n in (0, 1):
        with pytest.raises(runs.RunConfigError, match="at least 2"):
            check_shard_count(n)
    check_shard_count(2)

