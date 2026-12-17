"""recognition/grouping.py: scheme B's balanced window schedule (design 6). n windows of m = min(n, group_size) places;
window i shows at position j the place P[(i + d_j) mod n], with the permutation P and the m distinct offsets d drawn
from one random.Random seeded by the first 8 bytes of sha256 of the compact JSON [seed, question_key, k]. So every
place appears exactly m times, once in each position, and no window repeats a place; n = 0 gives no window.

The draw order is pinned here (P = rng.sample(range(n), n), then d = rng.sample(range(n), m)), so a schedule is
reproducible from its seed alone, without the code."""

import hashlib
import json
import random
from collections import Counter

import pytest

from shared_core.recognition.grouping import appearances, companions, schedule, windows

GROUP_SIZE = 8                  # the design's group size (config value; the tests pass it in)
SEED = 42                       # the design's config seed
LARGEST_POOL = 500              # above the largest real pool (433; design 10 counted 362 on main)


def _seed_int(seed, question_key, k):
    payload = json.dumps([seed, question_key, k], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _draws(n, m, seed, question_key, k):
    rng = random.Random(_seed_int(seed, question_key, k))
    perm = rng.sample(range(n), n)
    offsets = rng.sample(range(n), m)
    return perm, offsets


def test_the_design_worked_example():
    """Design 6: three candidates a, b, c (places 0, 1, 2), P = (b, c, a), offsets (0, 2, 1) -> windows (b, a, c),
    (c, b, a), (a, c, b): each candidate in each position exactly once."""
    a, b, c = 0, 1, 2
    got = windows((b, c, a), (0, 2, 1))
    assert got == [(b, a, c), (c, b, a), (a, c, b)]
    assert appearances(got, 3) == [3, 3, 3]
    assert companions(got, 3) == [2, 2, 2]


def test_windows_follow_the_formula():
    perm, offsets = (4, 0, 3, 1, 2), (3, 0, 4)
    got = windows(perm, offsets)
    assert got == [tuple(perm[(i + d) % 5] for d in offsets) for i in range(5)]
    assert got[0] == (1, 4, 2)


def test_schedule_is_the_pinned_draw_and_formula():
    for n, key, k in [(3, "p1", 8), (8, "p2", 16), (11, "q-7", 32), (40, "São Paulo text", 8)]:
        m = min(n, GROUP_SIZE)
        perm, offsets = _draws(n, m, SEED, key, k)
        assert schedule(n, GROUP_SIZE, SEED, key, k) == windows(perm, offsets)


def test_seed_payload_keeps_non_ascii_literal():
    """ensure_ascii=False: the key's UTF-8 bytes, not a \\u escape, are hashed."""
    payload = json.dumps([SEED, "São", 8], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert payload == b'[42,"S\xc3\xa3o",8]'
    n = 30
    escaped = int.from_bytes(hashlib.sha256(b'[42,"S\\u00e3o",8]').digest()[:8], "big")
    rng = random.Random(escaped)
    escaped_windows = windows(rng.sample(range(n), n), rng.sample(range(n), GROUP_SIZE))
    assert schedule(n, GROUP_SIZE, SEED, "São", 8) != escaped_windows


def test_empty_pool_has_no_window():
    assert schedule(0, GROUP_SIZE, SEED, "p0", 8) == []
    assert appearances([], 0) == []
    assert companions([], 0) == []


def _check_balanced(n, group_size, got):
    m = min(n, group_size)
    assert len(got) == n
    assert all(len(w) == m and len(set(w)) == m for w in got)             # no window repeats a place
    assert all(0 <= p < n for w in got for p in w)
    for j in range(m):                                                     # each place once in each position
        assert sorted(w[j] for w in got) == list(range(n))
    assert Counter(p for w in got for p in w) == Counter({p: m for p in range(n)})
    assert appearances(got, n) == [m] * n


@pytest.mark.parametrize("n", range(1, LARGEST_POOL + 1))
def test_balance_for_every_pool_size(n):
    """Design 10: every n from 1 to 500 (the largest real pool is 433), group size 8: each place exactly m times,
    once per position, no repeat."""
    _check_balanced(n, GROUP_SIZE, schedule(n, GROUP_SIZE, SEED, f"paper-{n}", 32))


@pytest.mark.parametrize("n,group_size", [(1, 1), (5, 1), (5, 3), (7, 7), (9, 2), (16, 8), (17, 8)])
def test_balance_for_other_group_sizes(n, group_size):
    _check_balanced(n, group_size, schedule(n, group_size, SEED, "p", 8))


def test_columns_are_rotations_of_one_permutation():
    """Position j is the first position shifted by d_j - d_0: the windows are cyclic, as the formula says."""
    n = 13
    got = schedule(n, GROUP_SIZE, SEED, "p13", 16)
    shifts = []
    for j in range(GROUP_SIZE):
        found = [e for e in range(n) if all(got[i][j] == got[(i + e) % n][0] for i in range(n))]
        assert len(found) == 1
        shifts.append(found[0])
    assert shifts[0] == 0 and len(set(shifts)) == GROUP_SIZE


def test_single_candidate_and_small_pools():
    assert schedule(1, GROUP_SIZE, SEED, "p", 8) == [(0,)]
    got = schedule(3, GROUP_SIZE, SEED, "p", 8)
    assert len(got) == 3 and all(sorted(w) == [0, 1, 2] for w in got)    # n < 8: every window shows the whole pool


def test_same_inputs_same_windows_and_each_input_matters():
    n = 20
    base = schedule(n, GROUP_SIZE, SEED, "p1", 8)
    assert base == schedule(n, GROUP_SIZE, SEED, "p1", 8)
    assert base != schedule(n, GROUP_SIZE, SEED, "p2", 8)                  # question key
    assert base != schedule(n, GROUP_SIZE, SEED, "p1", 16)                 # K
    assert base != schedule(n, GROUP_SIZE, SEED + 1, "p1", 8)              # seed


def test_appearances_and_companions_count_what_the_windows_show():
    got = [(0, 1), (1, 2), (2, 1)]
    assert appearances(got, 4) == [1, 3, 2, 0]
    assert companions(got, 4) == [1, 2, 1, 0]                              # distinct other places, met twice counts once


def test_companions_match_a_brute_force_count():
    n = 30
    got = schedule(n, GROUP_SIZE, SEED, "p30", 32)
    expected = [len({q for w in got if p in w for q in w} - {p}) for p in range(n)]
    assert companions(got, n) == expected
    assert all(GROUP_SIZE - 1 <= c <= n - 1 for c in expected)


@pytest.mark.parametrize("n,group_size", [(-1, 8), (5, 0), (5, -2)])
def test_bad_sizes_are_refused(n, group_size):
    with pytest.raises(ValueError):
        schedule(n, group_size, SEED, "p", 8)


def test_windows_refuse_repeated_offsets_or_a_non_permutation():
    with pytest.raises(ValueError):
        windows((0, 1, 2), (0, 0))
    with pytest.raises(ValueError):
        windows((0, 0, 2), (0, 1))
    with pytest.raises(ValueError):
        windows((0, 1, 2), (0, 3))
