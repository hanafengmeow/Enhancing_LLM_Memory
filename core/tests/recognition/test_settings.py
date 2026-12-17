"""recognition/settings.py: the method keys of a recognize experiment file, shared by starts_choice and popqa (design 3).
binary: labels ({yes, no}: non-empty texts, nothing else) and top_k (a whole number >= 1); comparative: group_size and
reply_margin_tokens (whole numbers >= 1), seed (a whole number), reply_format (multi | single) and empty_reply
(non-empty text without outer whitespace: replies are compared after their outer whitespace is stripped). Every key of
the file's method is required, a key of the other method is refused, and every refusal is a ConfigError."""

import pytest

from shared_core.common.config import ConfigError
from shared_core.recognition.schema import METHOD_NAMES
from shared_core.recognition.settings import METHOD_KEYS, check_method_settings

BINARY = {"method": "binary", "labels": {"yes": "Yes", "no": "No"}, "top_k": 20}
COMPARATIVE = {"method": "comparative", "group_size": 8, "seed": 42, "reply_format": "multi", "empty_reply": "NO_MATCH",
               "reply_margin_tokens": 16}


def test_method_keys():
    assert tuple(METHOD_KEYS) == METHOD_NAMES
    assert METHOD_KEYS == {"binary": ("labels", "top_k"),
                           "comparative": ("group_size", "seed", "reply_format", "empty_reply", "reply_margin_tokens")}


def test_good_settings_pass_with_the_other_keys_of_the_file():
    check_method_settings({**BINARY, "batch_size": 64, "description": "A"}, "a.yaml")
    check_method_settings({**COMPARATIVE, "reply_format": "single", "seed": 0}, "b.yaml")
    check_method_settings({**COMPARATIVE, "seed": -3}, "b.yaml")                  # a seed is any whole number


@pytest.mark.parametrize("change", [
    {"method": "ternary"},
    {"method": None},
    {"labels": {"yes": "Yes"}},
    {"labels": {"yes": "Yes", "no": "No", "maybe": "Maybe"}},
    {"labels": {"yes": "Yes", "no": ""}},
    {"labels": {"yes": "Yes", "no": 0}},
    {"labels": ["Yes", "No"]},
    {"top_k": 0},
    {"top_k": 2.5},
    {"top_k": True},
    {"top_k": "20"},
    {"group_size": 8},                       # a key of the other method
])
def test_binary_refusals(change):
    with pytest.raises(ConfigError, match="a.yaml"):
        check_method_settings({**BINARY, **change}, "a.yaml")


@pytest.mark.parametrize("change", [
    {"group_size": 0},
    {"group_size": -8},
    {"group_size": True},
    {"reply_margin_tokens": 0},
    {"reply_margin_tokens": 16.0},
    {"seed": "42"},
    {"seed": True},
    {"seed": 4.2},
    {"reply_format": "several"},
    {"reply_format": None},
    {"empty_reply": ""},
    {"empty_reply": " NO_MATCH"},
    {"empty_reply": None},
    {"top_k": 20},                           # a key of the other method
])
def test_comparative_refusals(change):
    with pytest.raises(ConfigError, match="b.yaml"):
        check_method_settings({**COMPARATIVE, **change}, "b.yaml")


@pytest.mark.parametrize("base,key", [(BINARY, k) for k in METHOD_KEYS["binary"]]
                         + [(COMPARATIVE, k) for k in METHOD_KEYS["comparative"]])
def test_every_method_key_is_required(base, key):
    with pytest.raises(ConfigError, match="c.yaml"):
        check_method_settings({k: v for k, v in base.items() if k != key}, "c.yaml")


def test_a_missing_method_is_refused():
    with pytest.raises(ConfigError):
        check_method_settings({k: v for k, v in BINARY.items() if k != "method"}, "d.yaml")
