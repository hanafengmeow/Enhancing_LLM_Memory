"""Method name -> its module (code.md: a variant is one file plus one line here). Imported on use, so a method's
module is loaded only by the runs that use it.

    method("binary")        -> shared_core.recognition.binary       (scheme A)
    method("comparative")   -> shared_core.recognition.comparative  (scheme B)
"""

from __future__ import annotations

from importlib import import_module

from .schema import METHOD_NAMES

METHODS = {"binary": "shared_core.recognition.binary", "comparative": "shared_core.recognition.comparative"}
assert tuple(METHODS) == METHOD_NAMES


def method(name: str):
    """The module of a method name; an unknown name is refused (ValueError)."""
    if name not in METHODS:
        raise ValueError(f"unknown recognition method {name!r}: one of {tuple(METHODS)}")
    return import_module(METHODS[name])
