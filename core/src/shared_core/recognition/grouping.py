"""Scheme B's balanced window schedule (docs/discussions/codex/design/2026-12-16_name_selection_ab.md section 6): pure
functions of the pool size n, the group size, the seed, the question key and K.

A question with n > 0 candidates (pool places 0 .. n-1) gets n windows of m = min(n, group_size) places. One generator,
random.Random seeded by the first 8 bytes (big-endian) of sha256 of the compact JSON [seed, question_key, k] (literal
Unicode), draws a permutation P = rng.sample(range(n), n) and then m distinct offsets d = rng.sample(range(n), m).
Window i shows at position j the place P[(i + d_j) mod n]. So every place appears exactly m times, once in each
position; a window never repeats a place (the offsets are distinct); there is no tail group. n = 0 gives no window.

Worked example (the design's): places a, b, c = 0, 1, 2, P = (b, c, a), offsets (0, 2, 1) ->
    windows((1, 2, 0), (0, 2, 1)) == [(1, 0, 2), (2, 1, 0), (0, 2, 1)]    i.e. (b, a, c), (c, b, a), (a, c, b)
"""

from __future__ import annotations

import hashlib
import json
import random


def seed_int(seed: int, question_key: str, k: int) -> int:
    """The generator's seed: the first 8 bytes of sha256 of the compact JSON [seed, question_key, k], big-endian."""
    payload = json.dumps([seed, question_key, k], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def windows(permutation, offsets) -> list[tuple[int, ...]]:
    """Window i, position j = permutation[(i + offsets[j]) % n], for i in range(n). Refuses a permutation that is not
    one of range(n), or offsets that repeat, leave range(n), or are more than n or none (n > 0)."""
    perm, offs = list(permutation), list(offsets)
    n = len(perm)
    if sorted(perm) != list(range(n)):
        raise ValueError(f"not a permutation of range({n}): {perm}")
    if n and not 1 <= len(offs) <= n:
        raise ValueError(f"{len(offs)} offsets for a pool of {n}: between 1 and n")
    if len(set(offs)) != len(offs) or any(not 0 <= d < n for d in offs):
        raise ValueError(f"offsets must be distinct values in range({n}): {offs}")
    return [tuple(perm[(i + d) % n] for d in offs) for i in range(n)]


def schedule(n: int, group_size: int, seed: int, question_key: str, k: int) -> list[tuple[int, ...]]:
    """The n windows of a pool of n places (module docstring); [] for n = 0."""
    if n < 0:
        raise ValueError(f"pool size {n} < 0")
    if group_size < 1:
        raise ValueError(f"group size {group_size} < 1")
    if n == 0:
        return []
    m = min(n, group_size)
    rng = random.Random(seed_int(seed, question_key, k))
    perm = rng.sample(range(n), n)
    offsets = rng.sample(range(n), m)
    return windows(perm, offsets)


def _check_places(wins, n: int) -> None:
    for w in wins:
        if any(not 0 <= p < n for p in w):
            raise ValueError(f"window {tuple(w)} holds a place outside range({n})")


def appearances(wins, n: int) -> list[int]:
    """How many windows show each place 0 .. n-1."""
    _check_places(wins, n)
    counts = [0] * n
    for w in wins:
        for p in w:
            counts[p] += 1
    return counts


def companions(wins, n: int) -> list[int]:
    """How many distinct other places each place 0 .. n-1 meets over all windows."""
    _check_places(wins, n)
    met: list[set[int]] = [set() for _ in range(n)]
    for w in wins:
        for p in w:
            met[p].update(w)
    return [len(s - {p}) for p, s in enumerate(met)]
