"""Tests for format_changing.common.experiments."""

from __future__ import annotations

import csv
import json
import re
import shlex
from pathlib import Path

import pytest
import yaml

from shared_core.common.config import ConfigError
from shared_core.common.runs import COMPLETE, STARTED, UpstreamError
from shared_core.common.shards import parse_shard

from format_changing.common.experiments import (
    EXPERIMENT_DIR,
    TASKS,
    cell_tag,
    load_evaluate_experiment,
    load_generate_experiment,
    resolve_experiment_file,
    shard_runs,
    shard_tag,
    valid_cells_for_task,
)


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _valid_cfg(**overrides) -> dict:
    cfg = {
        "description": "Test paper generation config",
        "step": "generate",
        "task": "paper",
        "model": "qwen3-32b",
        "tag": "fc-paper",
        "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"],
        "cells": ["nl_chat_0", "bib3", "list3_bibnames", "json_raw_3"],
        "max_new_tokens": 96,
        "batch_size": 16,
        "score_batch_size": 8,
    }
    cfg.update(overrides)
    return cfg


def test_valid_cells_counts_and_deduplication():
    assert TASKS == ("paper", "popqa", "popqa_diag_full", "popqa_diag_author")
    paper_cells = valid_cells_for_task("paper")
    popqa_cells = valid_cells_for_task("popqa")
    diag_full = valid_cells_for_task("popqa_diag_full")
    diag_author = valid_cells_for_task("popqa_diag_author")

    assert len(paper_cells) == 25
    assert len(set(paper_cells)) == 25
    assert "nl_chat_0" in paper_cells
    assert "nl_chat_3" in paper_cells
    assert "list3_bibnames" in paper_cells
    assert "chat0" not in paper_cells and "chat3" not in paper_cells

    assert len(popqa_cells) == 20
    assert len(set(popqa_cells)) == 20
    assert "nl_chat_0" in popqa_cells and "wiki_infobox_chat_3" in popqa_cells

    assert diag_full == ("chat0", "chat3", "list3", "bib0", "bib3", "bib3chat")
    assert diag_author == diag_full

    with pytest.raises(ConfigError, match="unknown task"):
        valid_cells_for_task("unknown")


def test_load_generate_experiment_valid(tmp_path):
    exp_file = _write_yaml(tmp_path / "gen_ok.yaml", _valid_cfg())
    loaded = load_generate_experiment(exp_file)
    assert loaded["file"] == exp_file.resolve()
    assert loaded["model"] == "qwen3-32b"
    assert loaded["cells"] == ["nl_chat_0", "bib3", "list3_bibnames", "json_raw_3"]


@pytest.mark.parametrize(
    ("mut", "match"),
    [
        (lambda c: c.update(extra_key=1), "unknown keys"),
        (lambda c: c.pop("batch_size"), "missing required key"),
        (lambda c: c.update(step="evaluate"), "step must be 'generate'"),
        (lambda c: c.update(task="other"), "unknown task"),
        (lambda c: c.update(model=None), "model must be"),
        (lambda c: c.update(model="not-a-model"), "unknown model"),
        (lambda c: c.update(inputs=[]), "inputs must be"),
        (lambda c: c.update(cells=[]), "cells must be"),
        (lambda c: c.update(cells=["nl_chat_0", "nl_chat_0"]), "duplicate"),
        (lambda c: c.update(cells=["chat0"]), "invalid cell"),
        (lambda c: c.update(cells=["chat3"]), "invalid cell"),
        (lambda c: c.update(max_new_tokens=0), "positive integer"),
        (lambda c: c.update(batch_size=True), "positive integer"),
        (lambda c: c.update(score_batch_size=-4), "positive integer"),
    ],
)
def test_load_generate_experiment_errors(tmp_path, mut, match):
    cfg = _valid_cfg()
    mut(cfg)
    exp_file = _write_yaml(tmp_path / "bad.yaml", cfg)
    with pytest.raises(ConfigError, match=match):
        load_generate_experiment(exp_file)


def test_resolve_experiment_file_missing():
    with pytest.raises(ConfigError, match="not found"):
        resolve_experiment_file("definitely_missing_experiment_xyz")


def test_shard_and_cell_tags():
    assert shard_tag("base", None) == "base"
    assert shard_tag("base", (2, 4)) == "base-s2of4"
    with pytest.raises(ConfigError, match="invalid shard"):
        shard_tag("base", (1, 1))
    with pytest.raises(ConfigError, match="invalid shard"):
        shard_tag("base", (5, 4))

    assert cell_tag("fc", "bib3") == "fc-bib3"
    assert cell_tag("fc", "bib3", limit=5) == "fc-bib3-smoke5"
    assert cell_tag("fc", "bib3", limit=200, shard=(1, 3)) == "fc-bib3-smoke200-s1of3"
    with pytest.raises(ConfigError, match="limit"):
        cell_tag("fc", "bib3", limit=0)


def _make_run(data_root: Path, step: str, name: str, status: str, **extra) -> Path:
    d = data_root / "data" / "runs" / step / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"status": status, **extra}), encoding="utf-8")
    return d


def test_shard_runs_finds_earliest_complete_and_reports_errors(data_root):
    card = {
        "settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96},
        "git_commit": "abc123",
    }
    r1_early = _make_run(data_root, "generate", "2026-12-18_qwen3-32b_fc-bib3-s1of2", COMPLETE, **card)
    _make_run(data_root, "generate", "2026-12-19_qwen3-32b_fc-bib3-s1of2", COMPLETE, **card)
    _make_run(data_root, "generate", "2026-12-17_qwen3-32b_fc-bib3-s2of2", STARTED, **card)
    r2_done = _make_run(data_root, "generate", "2026-12-18_qwen3-32b_fc-bib3-s2of2", COMPLETE, **card)

    found, ignored = shard_runs("generate", "fc-bib3", 2, "qwen3-32b")
    assert found == [r1_early, r2_done]
    assert len(ignored) == 2

    with pytest.raises(UpstreamError, match="missing"):
        shard_runs("generate", "fc-missing", 2, "qwen3-32b")

    _make_run(data_root, "generate", "2026-12-18_qwen3-32b_fc-inc", STARTED)
    with pytest.raises(UpstreamError, match="incomplete"):
        shard_runs("generate", "fc-inc", 1, "qwen3-32b")

    with pytest.raises(ValueError, match="n_shards"):
        shard_runs("generate", "fc-bib3", 0, "qwen3-32b")


@pytest.mark.parametrize(
    ("alt_extra", "match"),
    [
        ({"settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 64}, "git_commit": "abc123"}, "settings"),
        ({"settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96}, "git_commit": "def456"}, "git_commit"),
        ({"settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96, "model_revision": "rev2"}, "git_commit": "abc123"}, "model_revision"),
        ({"settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96, "chat_template_sha256": "b" * 64}, "git_commit": "abc123"}, "chat_template_sha256"),
        ({"settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96}, "git_commit": "abc123", "model_revision": "rev2"}, "model_revision"),
    ],
)
def test_shard_runs_refuses_mixed_versions_under_same_tag(data_root, alt_extra, match):
    base = {
        "settings": {"task": "paper", "cell": "bib3", "model": "qwen3-32b", "max_new_tokens": 96},
        "git_commit": "abc123",
    }
    _make_run(data_root, "generate", "2026-12-18_qwen3-32b_fc-mix", COMPLETE, **base)
    _make_run(data_root, "generate", "2026-12-19_qwen3-32b_fc-mix", COMPLETE, **alt_extra)
    with pytest.raises(UpstreamError, match=f"conflicting.*{match}"):
        shard_runs("generate", "fc-mix", 1, "qwen3-32b")


_JOB_LINE_RE = re.compile(
    r"^\s*(#.*)?$|^JOB_(SCRIPT|ARGS|GPU|HOURS|CHAIN|SHARDS|PACK|CHECKS|MEM|NAME)="
    r"(\(([^()\[\];&|`$<>\\\"']|'[^']*'|\"[^\"$`\\]*\")*\)|[^\[\]\s;&|`$<>()\\\"']*)$"
)
_SEVEN_MODELS = (
    "qwen3-32b", "llama-3.1-8b", "qwen3-14b", "mistral-small-3.2-24b",
    "olmo-3.1-32b", "llama-3.3-70b", "qwen2.5-72b",
)


def test_all_checked_in_yaml_configs_and_job_specs():
    fc_root = EXPERIMENT_DIR.parents[1]
    repo_root = fc_root.parent
    manifest_files = {r["file"] for r in csv.DictReader((fc_root / "data" / "inputs" / "manifest.csv").open(encoding="utf-8"))}
    gen_yamls = sorted(EXPERIMENT_DIR.glob("generate_*.yaml"))
    eval_yamls = sorted(EXPERIMENT_DIR.glob("evaluate_*.yaml"))
    assert len(gen_yamls) == 16 and len(eval_yamls) == 18

    gen_models = set()
    for y in gen_yamls:
        cfg = load_generate_experiment(y.name)
        gen_models.add(cfg["model"])
        assert set(cfg["inputs"]) <= manifest_files, y.name
    assert gen_models == set(_SEVEN_MODELS)
    for y in eval_yamls:
        cfg = load_evaluate_experiment(y.name)
        if cfg["task"] == "cross_model":
            assert all(not ("diag" in r and "popqa-v1" in r) for r in cfg["evaluate_runs"])

    jobs = sorted((fc_root / "jobs").glob("*.job"))
    assert len(jobs) == 64
    for slug in ("qwen3_32b", "llama_3_1_8b", "qwen3_14b", "mistral_small_3_2_24b", "olmo_3_1_32b", "llama_3_3_70b", "qwen2_5_72b"):
        assert (fc_root / "jobs" / f"generate_paper_{slug}_smoke.job").is_file()
        assert (fc_root / "jobs" / f"generate_paper_{slug}_smoke32.job").is_file()
        assert (fc_root / "jobs" / f"generate_popqa_{slug}_smoke.job").is_file()
    assert (fc_root / "jobs" / "generate_popqa_diag_author_qwen3_32b_smoke.job").is_file()

    cjk = re.compile(r"[\u4e00-\u9fff]")
    for jf in jobs:
        text = jf.read_text(encoding="utf-8")
        assert not cjk.search(text), jf.name
        kv: dict[str, str] = {}
        for lineno, line in enumerate(text.splitlines(), 1):
            assert _JOB_LINE_RE.match(line), f"{jf.name}:{lineno}: {line!r}"
            if line.startswith("JOB_"):
                k, v = line.split("=", 1)
                kv[k] = v
        script = kv["JOB_SCRIPT"]
        assert script in ("format_changing/scripts/generate/run.py", "format_changing/scripts/evaluate/run.py"), jf.name
        assert (repo_root / script).is_file(), script
        assert kv["JOB_GPU"] in ("h200", "a100", "none"), jf.name
        hours = int(kv["JOB_HOURS"])
        assert 1 <= hours <= 8, jf.name
        tokens = shlex.split(kv["JOB_ARGS"][1:-1])
        assert tokens[0] == "--exp" and len(tokens) >= 2, (jf.name, tokens)
        exp_name = tokens[1]
        is_gen = script.endswith("generate/run.py")
        exp = load_generate_experiment(exp_name) if is_gen else load_evaluate_experiment(exp_name)
        allowed_flags = {"--cell", "--cells", "--shard", "--limit", "--tag", "--accept-code-change"} if is_gen else set()
        i = 2
        while i < len(tokens):
            flag = tokens[i]
            assert flag in allowed_flags and i + 1 < len(tokens), (jf.name, flag)
            val = tokens[i + 1]
            if flag in ("--cell", "--cells"):
                assert set(val.split(",")) <= set(exp["cells"]), (jf.name, val)
            elif flag == "--shard":
                parse_shard(val)
            elif flag == "--limit":
                assert int(val) >= 1, (jf.name, val)
            i += 2
