"""The method keys of a recognize experiment file (design section 3), one rule for starts_choice and popqa: each
experiment checks its own shared keys (description, step, prompt, pools, batch_size, ...) and calls
check_method_settings for the keys of its method. No default in code: every key of the method is required.

    binary (A)     labels ({yes, no}: the two label texts, non-empty, nothing else), top_k (a whole number >= 1)
    comparative    group_size, reply_margin_tokens (whole numbers >= 1), seed (a whole number), reply_format (one of
                   schema.REPLY_FORMATS), empty_reply (non-empty text without outer whitespace: a reply is compared
                   after its outer whitespace is stripped, so a padded marker could never match)

Worked example: {"method": "comparative", "group_size": 8, "seed": 42, "reply_format": "multi",
"empty_reply": "NO_MATCH", "reply_margin_tokens": 16} passes; the same with "top_k": 20 added is refused.
"""

from __future__ import annotations

from ..common.config import ConfigError
from .schema import METHOD_NAMES, REPLY_FORMATS

METHOD_KEYS = {"binary": ("labels", "top_k"),
               "comparative": ("group_size", "seed", "reply_format", "empty_reply", "reply_margin_tokens")}
assert tuple(METHOD_KEYS) == METHOD_NAMES
POSITIVE_KEYS = ("top_k", "group_size", "reply_margin_tokens")
LABEL_KEYS = ("yes", "no")


def _whole(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def check_method_settings(exp: dict, where: str) -> None:
    """Refuses (ConfigError naming ``where``) an unknown method, a key of the method missing, a key of another method
    present, or a value out of range (module docstring). Keys of no method are left to the experiment's own check."""
    method = exp.get("method")
    if method not in METHOD_KEYS:
        raise ConfigError(f"{where}: method {method!r} is one of {METHOD_NAMES}")
    missing = [k for k in METHOD_KEYS[method] if k not in exp]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing} (every key of the {method} method is required)")
    other = [k for m, keys in METHOD_KEYS.items() if m != method for k in keys if k in exp]
    if other:
        raise ConfigError(f"{where}: {other} are not read by the {method} method")
    bad = [k for k in POSITIVE_KEYS if k in exp and not (_whole(exp[k]) and exp[k] >= 1)]
    if bad:
        raise ConfigError(f"{where}: {bad} must be whole numbers, at least 1")
    if method == "binary":
        labels = exp["labels"]
        if not (isinstance(labels, dict) and set(labels) == set(LABEL_KEYS)
                and all(isinstance(v, str) and v for v in labels.values())):
            raise ConfigError(f"{where}: labels must map {LABEL_KEYS} (nothing else) to non-empty label texts")
        return
    if not _whole(exp["seed"]):
        raise ConfigError(f"{where}: seed must be a whole number")
    if exp["reply_format"] not in REPLY_FORMATS:
        raise ConfigError(f"{where}: reply_format is one of {REPLY_FORMATS}")
    e = exp["empty_reply"]
    if not (isinstance(e, str) and e and e == e.strip()):
        raise ConfigError(f"{where}: empty_reply must be non-empty text without white space around it")
