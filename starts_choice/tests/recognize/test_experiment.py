"""The recognize experiment file (recognize/experiment.py, design section 3): every key present and none other, each
checked, the keys of the other method refused; one file per method whose pools table (model -> K -> people run
reference) serves every model, the command line picking the model and K; the two files of the design hold the 21
exact pool references of design section 8."""

import pytest

from shared_core.common.config import ConfigError

from starts_choice.recognize.experiment import load_experiment, pool_ref

PARTS = {8: "first8", 16: "first16", 32: "all"}
EARLY = {"qwen3-32b": "v3c", "qwen2.5-72b": "v3"}        # the two people runs of 2026-12-09 (the earlier judge)
LATE = ("llama-3.1-8b", "llama-3.3-70b", "mistral-small-3.2-24b", "olmo-3.1-32b", "qwen3-14b")   # 2026-12-16: readers
DESIGN_POOLS = {**{m: {k: f"people/2026-12-09_{m}_starts-{p}-{v}" for k, p in PARTS.items()} for m, v in EARLY.items()},
                **{m: {k: f"people/2026-12-16_{m}_starts-{p}-v3" for k, p in PARTS.items()} for m in LATE}}
INPUTS = ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]


@pytest.mark.parametrize("method", ["binary", "comparative"])
def test_the_design_s_two_files_load_with_the_21_pools(method):
    """One file per method, every model in its pools table (21 references: 7 models x K 8, 16, 32), the inputs of the
    people runs in their order, the prompt of its version."""
    exp = load_experiment(f"recognize_{method}_v1.yaml")
    assert (exp["step"], exp["method"], exp["version"], exp["prompt"]) == ("recognize", method, "v1", f"recognize_{method}_v1.txt")
    assert exp["pools"] == DESIGN_POOLS and sum(len(v) for v in exp["pools"].values()) == 21
    assert exp["papers"] == INPUTS
    assert isinstance(exp["batch_size"], int) and exp["batch_size"] >= 1


def test_the_binary_file_holds_scheme_a_s_settings():
    exp = load_experiment("recognize_binary_v1.yaml")
    assert exp["labels"] == {"yes": "Yes", "no": "No"}
    assert isinstance(exp["top_k"], int) and exp["top_k"] >= 1
    assert not {"group_size", "seed", "reply_format", "empty_reply", "reply_margin_tokens"} & set(exp)


def test_the_comparative_file_holds_scheme_b_s_settings():
    """Design 3 and 6: groups of 8, seed 42, papers pick any subset ("multi"), NO_MATCH, a margin of 16 tokens."""
    exp = load_experiment("recognize_comparative_v1.yaml")
    assert (exp["group_size"], exp["seed"], exp["reply_format"], exp["empty_reply"], exp["reply_margin_tokens"]) == \
        (8, 42, "multi", "NO_MATCH", 16)
    assert not {"labels", "top_k"} & set(exp)


def test_the_command_line_picks_a_pool_by_model_and_k():
    exp = load_experiment("recognize_binary_v1.yaml")
    assert pool_ref(exp, "olmo-3.1-32b", 16) == "people/2026-12-16_olmo-3.1-32b_starts-first16-v3"
    assert pool_ref(exp, "qwen3-32b", 32) == "people/2026-12-09_qwen3-32b_starts-all-v3c"
    with pytest.raises(ConfigError, match="gemma-4-31b"):                 # a model of models.yaml without a pool
        pool_ref(exp, "gemma-4-31b", 8)
    with pytest.raises(ConfigError, match="unknown model"):              # no key of models.yaml
        pool_ref(exp, "gpt", 8)
    with pytest.raises(ConfigError, match="12"):
        pool_ref(exp, "qwen3-32b", 12)


@pytest.mark.parametrize("method", ["binary", "comparative"])
@pytest.mark.parametrize("key", ["description", "step", "method", "version", "prompt", "papers", "pools", "batch_size"])
def test_a_missing_shared_key_is_refused(recognize_exp, method, key):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(recognize_exp(method, drop=(key,)))


@pytest.mark.parametrize("method, key", [("binary", "labels"), ("binary", "top_k"), ("comparative", "group_size"),
                                         ("comparative", "seed"), ("comparative", "reply_format"),
                                         ("comparative", "empty_reply"), ("comparative", "reply_margin_tokens")])
def test_a_missing_method_key_is_refused(recognize_exp, method, key):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(recognize_exp(method, drop=(key,)))


@pytest.mark.parametrize("method, change", [("binary", {"seed": 42}), ("binary", {"group_size": 8}),
                                            ("comparative", {"labels": {"yes": "Yes", "no": "No"}}),
                                            ("comparative", {"top_k": 5})])
def test_a_key_the_method_does_not_read_is_refused(recognize_exp, method, change):
    """A setting nothing reads would look as if it mattered (scheme A has no window and no seed)."""
    with pytest.raises(ConfigError, match="not read"):
        load_experiment(recognize_exp(method, **change))


@pytest.mark.parametrize("method, change, message", [
    ("binary", {"tag": "x"}, "unknown keys"), ("binary", {"shards": 4}, "unknown keys"),
    ("binary", {"step": "choose"}, "step"), ("binary", {"method": "contrast"}, "method"),
    ("binary", {"version": ""}, "version"), ("binary", {"version": "v_1"}, "version"),
    ("binary", {"prompt": "nothing.txt"}, "no prompt file"),
    ("binary", {"prompt": "recognize_comparative_v1.txt"}, "\\{candidate\\}"),
    ("comparative", {"prompt": "recognize_binary_v1.txt"}, "\\{candidates\\}"),
    ("binary", {"papers": []}, "papers"), ("binary", {"batch_size": 0}, "batch_size"), ("binary", {"batch_size": True}, "batch_size"),
    ("binary", {"labels": {"yes": "Yes"}}, "labels"), ("binary", {"labels": {"yes": "Yes", "no": "No", "maybe": "M"}}, "labels"),
    ("binary", {"labels": {"yes": "", "no": "No"}}, "labels"), ("binary", {"top_k": 0}, "top_k"),
    ("comparative", {"group_size": 0}, "group_size"), ("comparative", {"seed": "42"}, "seed"),
    ("comparative", {"reply_format": "many"}, "reply_format"), ("comparative", {"empty_reply": ""}, "empty_reply"),
    ("comparative", {"empty_reply": " NO_MATCH"}, "empty_reply"), ("comparative", {"reply_margin_tokens": 0}, "reply_margin_tokens")])
def test_a_wrong_value_is_refused(recognize_exp, method, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(recognize_exp(method, **change))


@pytest.mark.parametrize("pools, message", [
    ({}, "pools"),
    ({"gpt": {8: "people/2026-12-09_gpt_starts-first8-v3"}}, "unknown model"),
    ({"qwen3-32b": {}}, "qwen3-32b"),
    ({"qwen3-32b": {"8": "people/2026-12-09_qwen3-32b_starts-first8-v3c"}}, "K"),
    ({"qwen3-32b": {0: "people/2026-12-09_qwen3-32b_starts-first8-v3c"}}, "K"),
    ({"qwen3-32b": {8: "lists/2026-12-09_qwen3-32b_starts-first8-v3"}}, "people/"),
    ({"qwen3-32b": {8: ""}}, "people/"),
    ({"qwen3-32b": [8, 16]}, "qwen3-32b")])
def test_a_wrong_pools_table_is_refused(recognize_exp, pools, message):
    """The table maps a key of models.yaml to K (a whole number at least 1, as YAML writes 8) and K to a people run
    reference (people/<run id>), nothing else."""
    with pytest.raises(ConfigError, match=message):
        load_experiment(recognize_exp("binary", pools=pools))


V1_EXPERIMENT_SHA256 = "d3fe6beda8ef253a43829ec75f3fa5c0924118e3f1aa883049b357489869f029"   # v1 as its smoke run used it


def test_the_comparative_v2_file_is_v1_with_the_v2_prompt_and_version():
    """2026-12-17: v2 changes the prompt only (the reply rule, after the v1 smoke run's "Answer: " replies); every other
    setting is v1's, so runs land as comparative-k<K>-v2; v1's file is unchanged."""
    import hashlib
    from starts_choice.recognize.experiment import EXPERIMENTS_DIR
    v1, v2 = load_experiment("recognize_comparative_v1.yaml"), load_experiment("recognize_comparative_v2.yaml")
    assert (v2["version"], v2["prompt"]) == ("v2", "recognize_comparative_v2.txt")
    same = lambda e: {k: v for k, v in e.items() if k not in ("version", "prompt", "description", "file")}   # noqa: E731
    assert same(v2) == same(v1) and v2["pools"] == DESIGN_POOLS
    assert hashlib.sha256((EXPERIMENTS_DIR / "recognize_comparative_v1.yaml").read_bytes()).hexdigest() == V1_EXPERIMENT_SHA256
    assert (v1["version"], v1["prompt"]) == ("v1", "recognize_comparative_v1.txt")
