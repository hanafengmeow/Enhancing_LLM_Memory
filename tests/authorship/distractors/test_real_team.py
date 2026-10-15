"""real_team: the false lists are real author lists of other papers (elm.authorship.distractors.real_team)."""

import random
from collections import Counter

import pytest

from elm.authorship.distractors.real_team import (ANY_BIN, REUSE_CAP, SEED_TEXT, WINDOW_NAMES, WINDOWS, _windows, build,
                                                  draw_all, draw_order, make_pool, paper_rng)
from elm.authorship.names import LIST_CAP
from elm.common.config import ConfigError, load_config

BINS = ["b0", "b1", "b2", "b3", "b4"]
GIVEN = ["Ann", "Bob", "Cy", "Dee", "Eve", "Fay", "Gus", "Hal", "Ian", "Jo", "Kim", "Lou"]


def names(team: str, k: int) -> list[str]:
    """k names whose keys ("xa_a", "xb_b", ...) are shared with no other team's."""
    return [f"{GIVEN[j]} {team}{chr(97 + j)}" for j in range(k)]


def paper(pid, authors, bin="b2", year=2000, field="f"):
    return {"paper_id": pid, "field": field, "citation_bin": bin, "year": year, "authors": authors}


ME = paper("me", ["Ann Adams", "Bob Brown"])
SAME_BIN = [paper("q1", names("Q", 2), year=1999), paper("q2", names("R", 2), year=2005),
            paper("q3", names("S", 2), year=2000), paper("q4", names("T", 2), year=1990)]
UNFIT = [paper("shared", ["A. Adams", "Kim Kay"]),           # shares a key with the true list
         paper("field", names("U", 2), field="g"),           # another field
         paper("size", names("V", 3))]                       # another list size
NEAR = [paper("n1", names("W", 2), bin="b1"), paper("n3", names("X", 2), bin="b3", year=2001)]
FAR = [paper("f0", names("Y", 2), bin="b0"), paper("f4", names("Z", 2), bin="b4")]


def rng(seed=0):
    return random.Random(seed)


def test_same_field_same_size_no_shared_key_closest_year_first():
    pool = make_pool([ME, *SAME_BIN, *UNFIT, *NEAR, *FAR], BINS)
    s = build(ME, pool, 3, rng())
    assert s.sources == ["q3", "q1", "q2"]                   # years 2000, 1999, 2005; q4 (1990) is further
    assert s.lists == [["A. Sa", "B. Sb"], ["A. Qa", "B. Qb"], ["A. Ra", "B. Rb"]]
    assert s.window == 0 and s.over_cap == 0                 # the same bin sufficed: no widening


def test_no_shared_author_is_judged_on_the_names_the_question_shows():
    """The audit's worked example (DUP-C2): "Sanghyun (Hugh) Kim" is shown "S. Kim". Its stored text keys
    hugh_s, so the old rule let a false list show the same "S. Kim"; the shown key kim_s excludes it, and a
    list with "S. Hugh" (another person to the reader) is no longer excluded."""
    me = paper("me", ["Sanghyun (Hugh) Kim", "Bob Brown"])
    kim = paper("kim", ["Seo Kim", "Kim Kay"], year=2000)            # shows "S. Kim": the same name as the true list
    hugh = paper("hugh", ["S. Hugh", "Lou Lane"], year=2001)         # shows "S. Hugh": not a name of the true list
    s = build(me, make_pool([me, kim, hugh, *SAME_BIN], BINS), 3, rng())
    assert "kim" not in s.sources and set(s.sources) == {"q3", "q1", "hugh"}   # 2000, then 1999 and 2001; kim (2000) is out
    assert make_pool([me], BINS).teams["me"].keys == {"kim_s", "brown_b"}


def test_bins_widen_step_by_step_only_until_enough_qualify():
    pool = make_pool([ME, *SAME_BIN, *NEAR, *FAR], BINS)
    used = Counter({p["paper_id"]: REUSE_CAP for p in SAME_BIN})   # the same bin is used up
    s = build(ME, pool, 3, rng(), used=used)
    assert s.window == 2                                      # one bin each way gives only n1, n3
    # the nearest bins first, then the year: n1 and n3 (one bin away; n3 a year off) before f0 or f4
    # (two bins away, the paper's year)
    assert s.sources[:2] == ["n1", "n3"] and s.sources[2] in ("f0", "f4")
    assert s.over_cap == 0


def test_any_bin_then_the_least_used_sources_over_the_cap():
    pool = make_pool([ME, *SAME_BIN, *FAR], BINS)
    used = Counter({p["paper_id"]: REUSE_CAP for p in SAME_BIN})
    used["q1"] += 1                                           # the most used of all
    s = build(ME, pool, 3, rng(), used=used)
    assert s.window == ANY_BIN and s.over_cap == 1
    assert set(s.sources) == {"f0", "f4", "q3"}               # the free ones, then the least used, closest year
    assert used["q3"] == REUSE_CAP + 1 and used["f0"] == used["f4"] == 1


def test_any_bin_still_ranks_by_bin_distance_before_year():
    # the paper is in the top bin b4; b4, b3 and b2 have no free source but one in b3 (a far year); b0
    # has three of the paper's year. "Any bin" takes the b3 source first, then the nearest of b0.
    top = paper("me", ["Ann Adams", "Bob Brown"], bin="b4")
    near = paper("n3", names("X", 2), bin="b3", year=1980)
    low = [paper(f"l{i}", names(chr(80 + i), 2), bin="b0") for i in range(3)]
    used_up = [paper(f"u{i}", names(chr(70 + i), 2), bin="b4") for i in range(3)]
    used = Counter({p["paper_id"]: REUSE_CAP for p in used_up})
    s = build(top, make_pool([top, near, *low, *used_up], BINS), 3, rng(), used=used)
    assert s.window == ANY_BIN and s.sources[0] == "n3" and set(s.sources[1:]) <= {"l0", "l1", "l2"}
    # over the cap too: among equally used sources the nearest bin comes before the closest year
    used = Counter({p["paper_id"]: REUSE_CAP for p in [near, *low]})
    s = build(top, make_pool([top, near, *low], BINS), 3, rng(), used=used)
    assert s.over_cap == 3 and s.sources[0] == "n3"


def test_draw_order_is_seeded_and_ignores_the_order_the_papers_come_in():
    papers = [paper(f"p{i:02d}", names("Q", 2), bin=BINS[i // 8]) for i in range(40)]   # sorted by bin
    order = draw_order(papers, 42)
    assert sorted(p["paper_id"] for p in order) == [p["paper_id"] for p in papers]      # a permutation
    assert order == draw_order(list(reversed(papers)), 42) and order != draw_order(papers, 43)
    assert [p["citation_bin"] for p in order] != sorted(p["citation_bin"] for p in order)   # not by bin
    assert {p["citation_bin"] for p in order[:10]} != {"b0"}


def test_the_reuse_cap_and_the_widening_steps_come_from_base_yaml():
    team = load_config()["prepare"]["team"]
    assert team == {"reuse_cap": 3, "bin_windows": [0, 1, 2, "any"]}
    assert REUSE_CAP == 3 and WINDOWS == (0, 1, 2, 3) and ANY_BIN == 3      # the bin_window values of the items
    assert WINDOW_NAMES == {0: "the same bin", 1: "one bin each way", 2: "two bins each way", 3: "any bin"}


def test_bin_windows_must_widen_from_the_same_bin_and_end_with_any():
    assert _windows([0, 2, "any"]) == (0, 2, 3) and _windows([0, "any"]) == (0, 1)   # "any" is one past the widest
    for bad in ([0, 1, 2], [1, 2, "any"], [0, 2, 1, "any"], [0, 0, "any"], ["any"], [], [0, "1", "any"], [0, True, "any"]):
        with pytest.raises(ConfigError, match="bin_windows"):
            _windows(bad)


def test_paper_rng_is_seeded_by_the_seed_the_paper_and_a_fixed_text():
    # the seed strings with which data/prepared/ was drawn: "<seed>-<paper id>-real_team" (and "-team_b" for
    # the second draw); the text is SEED_TEXT, not the registry name, so renaming the method changes no item
    assert SEED_TEXT == "real_team"
    assert paper_rng(42, "p1").random() == random.Random("42-p1-real_team").random()
    assert paper_rng(42, "p1", "team_b").random() == random.Random("42-p1-real_team-team_b").random()
    assert paper_rng(42, "p1").random() != paper_rng(42, "p2").random() != paper_rng(43, "p1").random()


def test_draw_all_draws_in_the_seeded_order_and_returns_in_the_input_order():
    papers = [paper(f"p{i:02d}", names(chr(65 + i), 2), bin=BINS[i % 5]) for i in range(12)]
    calls = []

    def draw(p, r):
        calls.append(p["paper_id"])
        return p["paper_id"], r.random()

    out = draw_all(papers, 42, draw)
    assert calls == [p["paper_id"] for p in draw_order(papers, 42)]                       # the counter's order
    assert out == [(p["paper_id"], paper_rng(42, p["paper_id"]).random()) for p in papers]  # the input order, own rng
    assert draw_all(list(reversed(papers)), 42, draw) == list(reversed(out))               # the order given does not matter
    assert [r for _, r in draw_all(papers, 42, draw, "team_b")] == [paper_rng(42, p["paper_id"], "team_b").random()
                                                                     for p in papers]


def test_the_reuse_cap_counts_and_skips():
    pool = make_pool([ME, *SAME_BIN, *NEAR], BINS)
    used = Counter()
    for _ in range(REUSE_CAP):
        assert build(ME, pool, 3, rng(), used=used).sources == ["q3", "q1", "q2"]
    assert used == Counter({"q3": 3, "q1": 3, "q2": 3})
    s = build(ME, pool, 3, rng(), used=used)
    assert s.window == 1 and sorted(s.sources) == ["n1", "n3", "q4"] and s.over_cap == 0


def test_without_a_counter_there_is_no_cap_and_excluded_papers_stay_out():
    pool = make_pool([ME, *SAME_BIN, *NEAR, *FAR], BINS)
    used = Counter({p["paper_id"]: REUSE_CAP for p in SAME_BIN})
    s = build(ME, pool, 16, rng(), exclude={"q1"})
    assert "q1" not in s.sources and len(s.sources) == 7 and s.window == ANY_BIN
    assert used == Counter({p["paper_id"]: REUSE_CAP for p in SAME_BIN})   # untouched


def test_ties_are_broken_by_the_rng_deterministically():
    tied = [paper(f"t{i}", names(chr(65 + i), 2)) for i in range(6)]       # same bin, same year
    pool = make_pool([ME, *tied], BINS)
    a, b = build(ME, pool, 2, rng(5)), build(ME, pool, 2, rng(5))
    assert a.sources == b.sources and set(a.sources) <= {p["paper_id"] for p in tied}
    assert any(build(ME, pool, 2, rng(seed)).sources != a.sources for seed in range(1, 20))


def test_the_side_of_the_cap_is_a_hard_constraint_so_et_al_is_uniform():
    long_me = paper("me", names("M", LIST_CAP + 4))
    exact = [paper(f"e{i}", names(chr(65 + i), LIST_CAP)) for i in range(3)]                  # 8 authors, this year
    longer = [paper(f"l{i}", names(chr(80 + i), LIST_CAP + 1), year=1980) for i in range(3)]  # 9 authors, far year
    s = build(long_me, make_pool([long_me, *exact, *longer], BINS), 3, rng())
    assert sorted(s.sources) == ["l0", "l1", "l2"] and s.et_al_mismatch == 0
    assert all(len(lst) == LIST_CAP + 1 for lst in s.lists)   # every author is kept; the question shows 8 + "et al."
    # the short side is used only when the long side has too few, however close the short papers' years
    # are, and the item records how many lists do not match the true list's "et al."
    few = build(long_me, make_pool([long_me, *exact, longer[0]], BINS), 3, rng())
    assert few.sources[0] == "l0" and len(few.sources) == 3 and set(few.sources[1:]) <= {"e0", "e1", "e2"}
    assert few.et_al_mismatch == 2 and few.window == ANY_BIN and few.over_cap == 0
    # the other way round: an 8-author paper gets 8-author lists; long lists only as a fallback
    short_me = paper("me", names("M", LIST_CAP))
    s = build(short_me, make_pool([short_me, *exact, *longer], BINS), 3, rng())
    assert sorted(s.sources) == ["e0", "e1", "e2"] and s.et_al_mismatch == 0
    # a list under the cap has no other side: nothing to fall back to
    s = build(ME, make_pool([ME, paper("x", names("X", 3))], BINS), 3, rng())
    assert s.sources == [] and s.et_al_mismatch == 0


def test_the_same_side_over_the_cap_comes_before_the_other_side():
    long_me = paper("me", names("M", LIST_CAP + 4))
    exact = [paper(f"e{i}", names(chr(65 + i), LIST_CAP)) for i in range(3)]
    longer = [paper(f"l{i}", names(chr(80 + i), LIST_CAP + 1)) for i in range(2)]
    used = Counter({"l0": REUSE_CAP, "l1": REUSE_CAP})
    s = build(long_me, make_pool([long_me, *exact, *longer], BINS), 3, rng(), used=used)
    assert sorted(s.sources[:2]) == ["l0", "l1"] and s.sources[2].startswith("e")
    assert s.over_cap == 2 and s.et_al_mismatch == 1


def test_excluded_lists_are_never_chosen_whichever_paper_carries_them():
    twin = paper("twin", names("Q", 2), year=2001)                       # the same names as q1
    pool = make_pool([ME, *SAME_BIN, twin], BINS)
    s = build(ME, pool, 3, rng(), exclude={"q1"}, exclude_lists=[["A. Qa", "B. Qb"]])
    assert "twin" not in s.sources and "q1" not in s.sources and sorted(s.sources) == ["q2", "q3", "q4"]
    s = build(ME, pool, 3, rng(), exclude_lists=[ME["authors"]])                                   # harmless
    assert s.sources[0] == "q3" and len(s.sources) == 3 and len({tuple(lst) for lst in s.lists}) == 3


def test_identical_teams_count_once():
    twins = [paper("t1", names("Q", 2)), paper("t2", names("Q", 2), year=2001)]
    s = build(ME, make_pool([ME, *twins, *SAME_BIN[1:]], BINS), 3, rng())
    assert len({tuple(lst) for lst in s.lists}) == 3 and not {"t1", "t2"} <= set(s.sources)


def test_fewer_than_n_when_the_pool_is_small():
    s = build(ME, make_pool([ME, SAME_BIN[0]], BINS), 3, rng())
    assert s.sources == ["q1"] and s.window == ANY_BIN
    none = build(ME, make_pool([ME], BINS), 3, rng())
    assert none.lists == [] and none.sources == [] and none.window is None
    assert WINDOWS == (0, 1, 2, ANY_BIN)
