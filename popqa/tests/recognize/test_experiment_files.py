"""The two recognize experiment files (one per method, design 3) and their reading (pipeline.load_settings): every key
required and checked, a pools table model -> K -> the exact merge run reference of design section 8 (Qwen3-32B only:
8 -> merge/2026-12-14_qwen3-32b_starts-first8, 16 -> ..._starts-first16, 32 -> merge/2026-12-09_qwen3-32b_starts-all2,
never the rules-only starts-all pool), the model and K chosen on the command line, nothing else defaulted."""

import pytest
import yaml

from shared_core.common.config import ConfigError

from popqa.common.experiment import EXPERIMENTS_DIR
from popqa.recognize.pipeline import load_settings

from .conftest import POOLS

COMMON = {"description", "step", "method", "tag", "pools", "prompt", "batch_size"}
BINARY = COMMON | {"labels", "top_k"}
COMPARATIVE = COMMON | {"group_size", "seed", "reply_format", "empty_reply", "reply_margin_tokens"}


def read(name):
    return yaml.safe_load((EXPERIMENTS_DIR / name).read_text(encoding="utf-8"))


def test_the_binary_file():
    e = read("recognize_binary_v1.yaml")
    assert set(e) == BINARY and e["step"] == "recognize" and e["method"] == "binary" and e["tag"] == "v1"
    assert e["prompt"] == "recognize_binary_v1.txt" and e["labels"] == {"yes": "Yes", "no": "No"}
    assert isinstance(e["top_k"], int) and e["top_k"] >= 1 and isinstance(e["batch_size"], int)


def test_the_comparative_file():
    e = read("recognize_comparative_v1.yaml")
    assert set(e) == COMPARATIVE and e["step"] == "recognize" and e["method"] == "comparative" and e["tag"] == "v1"
    assert e["prompt"] == "recognize_comparative_v1.txt"
    assert (e["group_size"], e["seed"], e["reply_format"], e["empty_reply"], e["reply_margin_tokens"]) == \
           (8, 42, "single", "NO_MATCH", 16)


# Qwen3-14B's pools (merge runs of 2026-12-17, reviewed by Codex on 2026-12-17) are bound only to the files in use:
# scheme A's v1 and scheme B's v2; scheme B's v1 is archived (pinned by sha256 below) and keeps Qwen3-32B's pools only.
POOLS_QWEN3_14B = {8: "merge/2026-12-17_qwen3-14b_starts-first8", 16: "merge/2026-12-17_qwen3-14b_starts-first16",
                   32: "merge/2026-12-17_qwen3-14b_starts-all2"}
# Qwen2.5-72B's and Llama-3.3-70B's pools (merge runs of 2026-12-17, commit f8dd9708; reviewed by Codex on 2026-12-18,
# the same judging as Qwen3-14B's, the ECHO limit kept as known): bound to the same two files in use only.
NEW_POOLS = {m: {8: f"merge/2026-12-17_{m}_starts-first8", 16: f"merge/2026-12-17_{m}_starts-first16",
                 32: f"merge/2026-12-17_{m}_starts-all2"} for m in ("qwen2.5-72b", "llama-3.3-70b")}
IN_USE = {"qwen3-32b", "qwen3-14b", *NEW_POOLS}


@pytest.mark.parametrize("name", ["recognize_binary_v1.yaml", "recognize_comparative_v1.yaml",
                                  "recognize_comparative_v2.yaml"])
def test_the_pools_table_holds_the_three_qwen3_32b_pools_of_design_section_8(name):
    assert read(name)["pools"]["qwen3-32b"] == POOLS
    assert "merge/2026-12-09_qwen3-32b_starts-all" not in read(name)["pools"]["qwen3-32b"].values()


@pytest.mark.parametrize("name,models", [("recognize_binary_v1.yaml", IN_USE),
                                         ("recognize_comparative_v2.yaml", IN_USE),
                                         ("recognize_comparative_v1.yaml", {"qwen3-32b"})])
def test_qwen3_14b_pools_are_bound_to_the_files_in_use_only(name, models):
    pools = read(name)["pools"]
    assert set(pools) == models
    if "qwen3-14b" in models:
        assert pools["qwen3-14b"] == POOLS_QWEN3_14B
    for m, table in NEW_POOLS.items():
        if m in models:
            assert pools[m] == table


@pytest.mark.parametrize("k", [8, 16, 32])
def test_qwen3_14b_and_k_pick_its_own_pool(k):
    for name in ("recognize_binary_v1.yaml", "recognize_comparative_v2.yaml"):
        s = load_settings(name, "qwen3-14b", k)
        assert (s["model"], s["k"], s["pool"]) == ("qwen3-14b", k, POOLS_QWEN3_14B[k])


@pytest.mark.parametrize("model", sorted(NEW_POOLS))
@pytest.mark.parametrize("k", [8, 16, 32])
def test_each_new_model_and_k_pick_its_own_pool(model, k):
    for name in ("recognize_binary_v1.yaml", "recognize_comparative_v2.yaml"):
        s = load_settings(name, model, k)
        assert (s["model"], s["k"], s["pool"]) == (model, k, NEW_POOLS[model][k])
    with pytest.raises(ConfigError):
        load_settings("recognize_comparative_v1.yaml", model, k)      # the archived v1 file keeps Qwen3-32B only


@pytest.mark.parametrize("k", [8, 16, 32])
def test_the_model_and_k_pick_one_pool(k):
    s = load_settings("recognize_binary_v1.yaml", "qwen3-32b", k)
    assert (s["model"], s["k"], s["pool"]) == ("qwen3-32b", k, POOLS[k])
    assert s["file"] == EXPERIMENTS_DIR / "recognize_binary_v1.yaml"


def test_a_model_or_k_outside_the_table_is_refused():
    with pytest.raises(ConfigError):
        load_settings("recognize_binary_v1.yaml", "mistral-small-3.2-24b", 8)   # a model with no PopQA pool yet
    with pytest.raises(ConfigError):
        load_settings("recognize_binary_v1.yaml", "qwen3-32b", 12)
    with pytest.raises(ConfigError):
        load_settings("recognize_binary_v1.yaml", "no-such-model", 8)


def _write(tmp_path, name, **change):
    """The real file with ``change`` (None: the key removed), written as YAML (int keys of the pools table kept)."""
    e = {**read(name), **change}
    for k in [k for k, v in change.items() if v is None]:
        del e[k]
    f = tmp_path / name
    f.write_text(yaml.safe_dump(e), encoding="utf-8")
    return f


@pytest.mark.parametrize("name", ["recognize_binary_v1.yaml", "recognize_comparative_v1.yaml"])
def test_the_files_written_back_unchanged_are_read(tmp_path, name):
    """The control of the refusals below: the same writing with no change is accepted."""
    assert load_settings(_write(tmp_path, name), "qwen3-32b", 32)["pool"] == POOLS[32]


@pytest.mark.parametrize("change", [{"top_k": None}, {"extra": 1}, {"step": "choose"}, {"method": "contrastive"},
                                    {"batch_size": 0}, {"labels": {"yes": "Yes"}}, {"labels": {"yes": "Yes", "no": "No",
                                                                                               "maybe": "?"}}])
def test_a_binary_file_with_a_key_missing_unknown_or_out_of_range_is_refused(tmp_path, change):
    with pytest.raises(ConfigError):
        load_settings(_write(tmp_path, "recognize_binary_v1.yaml", **change), "qwen3-32b", 8)


@pytest.mark.parametrize("change", [{"group_size": None}, {"top_k": 5}, {"reply_format": "several"},
                                    {"empty_reply": ""}, {"group_size": 0}, {"reply_margin_tokens": 0}])
def test_a_comparative_file_with_a_key_missing_unknown_or_out_of_range_is_refused(tmp_path, change):
    with pytest.raises(ConfigError):
        load_settings(_write(tmp_path, "recognize_comparative_v1.yaml", **change), "qwen3-32b", 8)


def test_the_comparative_v2_file_is_v1_with_the_v2_prompt_and_tag():
    """2026-12-17: v2 changes the prompt only (the reply rule); every other setting is v1's; v1 is unchanged."""
    import hashlib
    v1, v2 = read("recognize_comparative_v1.yaml"), read("recognize_comparative_v2.yaml")
    assert (v2["tag"], v2["prompt"]) == ("v2", "recognize_comparative_v2.txt")
    assert {k: v for k, v in v2.items() if k not in ("tag", "prompt", "description", "pools")} == \
           {k: v for k, v in v1.items() if k not in ("tag", "prompt", "description", "pools")}
    assert v2["pools"]["qwen3-32b"] == v1["pools"]["qwen3-32b"]       # v2 adds other models' pools, never changes v1's
    assert hashlib.sha256((EXPERIMENTS_DIR / "recognize_comparative_v1.yaml").read_bytes()).hexdigest() == \
           "675ecfdda04501f1b39f9e1c976509845ca0930afed990aa4b345d50103f30c9"


def test_the_v2_file_loads_and_names_its_runs_v2():
    from popqa.recognize.pipeline import run_tag
    s2 = load_settings("recognize_comparative_v2.yaml", "qwen3-32b", 8)
    assert (s2["tag"], s2["prompt"], s2["pool"]) == ("v2", "recognize_comparative_v2.txt", POOLS[8])
    assert run_tag(s2, None) == "comparative-k8-v2" and run_tag(s2, 5) == "comparative-k8-v2-smoke5"
    s1 = load_settings("recognize_comparative_v1.yaml", "qwen3-32b", 8)
    assert run_tag(s1, 5) == "comparative-k8-v1-smoke5" and s1["prompt"] == "recognize_comparative_v1.txt"
