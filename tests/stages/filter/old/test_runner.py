"""End-to-end test of the old filter path's runner (elm.stages.filter.old.runner) with fake backends.

No model and no network: a fake backend answers the questions, so we can
check the shuffles, the jsonl files, resume, the scoring and the grouping.
Needs the Step 0 outputs in data/prepared (run scripts/prepare/build_questions.py first).
"""

import json
import tempfile
from pathlib import Path

import pytest

from elm.authorship.papers import load_candidate_papers
from elm.common.config import prepared_dir
from elm.stages.filter.old.runner import run_filter
from elm.stages.filter.old.report import summarize_old
from elm.stages.filter.results import GROUPS_FILE, MC_FILE, MC_KEYS, OPEN_FILE, OPEN_KEYS

N = 6  # papers used in the test

pytestmark = pytest.mark.skipif(
    not (prepared_dir() / "papers_9108.csv").exists(),
    reason="data/prepared is empty: run scripts/prepare/build_questions.py first",
)


class OracleBackend:
    """Knows every paper in MC. In the open question it says the right
    authors for papers in ``says`` and nothing for the others."""

    name = "fake-oracle"

    def __init__(self, papers, says):
        self.by_title = {p["title"]: p for p in papers}
        self.says = says
        self.calls = 0

    def mc(self, question_text):
        self.calls += 1
        # Find the option line that is exactly some paper's true author list
        # (works with and without the title in the question).
        block = question_text.split("Now, answer the following question:")[-1]
        truths = {", ".join(p["authors"]) for p in self.by_title.values()}
        chosen = next(line[0] for line in block.splitlines() if line[1:3] == ": " and line[3:] in truths)
        return {"probs": None, "chosen": chosen, "answer_text": chosen}

    def open(self, title, year):
        self.calls += 1
        p = self.by_title[title]
        return "; ".join(p["authors"]) if p["paper_id"] in self.says else ""


class AlwaysABackend:
    """Always answers A and never names anyone."""

    name = "fake-always-a"

    def mc(self, question_text):
        return {"probs": {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}, "chosen": "A", "answer_text": None}

    def open(self, title, year):
        return ""


@pytest.fixture()
def out_dir():
    # A temporary folder INSIDE the project (tests/), removed after the test.
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_step1_") as d:
        yield Path(d)


def _lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_oracle_run_resume_and_groups(out_dir):
    papers = load_candidate_papers(limit=N)
    says = {p["paper_id"] for p in papers[: N // 2]}
    backend = OracleBackend(papers, says)

    run_filter(backend, out_dir, limit=N, modes=["random_field", "same_field_swap"])
    mc, op = _lines(out_dir / MC_FILE), _lines(out_dir / OPEN_FILE)
    assert len(mc) == N * 2 * 2          # papers x modes x shuffles
    assert len(op) == N
    assert all(r["correct"] == 1 for r in mc)

    # shuffle 0 keeps the stored order; shuffle 1 moves the correct letter
    for r in mc:
        assert sorted(r["order"]) == [0, 1, 2, 3]
        if r["shuffle"] == 0:
            assert r["order"] == [0, 1, 2, 3]
    by_key = {(r["paper_id"], r["mode"], r["shuffle"]): r for r in mc}
    for (pid, mode, k), r in by_key.items():
        if k == 1:
            assert r["correct_label"] != by_key[(pid, mode, 0)]["correct_label"]

    # resume: nothing left to do, no new lines, no new calls
    calls = backend.calls
    run_filter(backend, out_dir, limit=N, modes=["random_field", "same_field_swap"])
    assert backend.calls == calls
    assert len(_lines(out_dir / MC_FILE)) == len(mc)

    df, table = summarize_old(out_dir, verbose=False)
    assert (out_dir / GROUPS_FILE).exists()
    groups = dict(zip(df["paper_id"], df["group"]))
    for p in papers:
        expected = "knows_and_says" if p["paper_id"] in says else "knows_but_cant_say"
        assert groups[p["paper_id"]] == expected
    assert table.loc["all", "n"] == N
    assert table.loc["all", "n_knows_but_cant_say"] == N - len(says)
    assert table.loc["all", "mc_v1_both_right_%"] == pytest.approx(100.0)


def test_written_lines_have_exactly_the_documented_keys(out_dir):
    run_filter(AlwaysABackend(), out_dir, limit=2, modes=["random_field"])
    assert all(tuple(r) == MC_KEYS for r in _lines(out_dir / MC_FILE))
    assert all(tuple(r) == OPEN_KEYS for r in _lines(out_dir / OPEN_FILE))


def test_always_a_never_knows(out_dir):
    # The correct letter moves between the two shuffles, so a model that
    # always says "A" can never be right both times.
    run_filter(AlwaysABackend(), out_dir, limit=N)
    df, table = summarize_old(out_dir, verbose=False)
    assert set(df["group"]) == {"does_not_know"}
    assert table.loc["all", "n_knows_but_cant_say"] == 0
    for r in _lines(out_dir / OPEN_FILE):
        assert (r["m"], r["h"]) == (0, 0) and r["hr2"] == 1.0
        assert r["hr4"] is None          # NaN is written as null


def test_parallel_path_gives_same_lines(out_dir):
    papers = load_candidate_papers(limit=N)
    backend = OracleBackend(papers, says=set())
    run_filter(backend, out_dir, limit=N, n_workers=4, modes=["random_field", "same_field_swap"])
    assert len(_lines(out_dir / MC_FILE)) == N * 2 * 2
    assert len(_lines(out_dir / OPEN_FILE)) == N


# ── more MC modes: no_title control, collaborator_swap, strict / hard flags ──

class TitleNeededBackend(OracleBackend):
    """Right when the title is shown; without the title it always says A."""

    def mc(self, question_text):
        if "titled '" not in question_text.split("Now, answer the following question:")[-1]:
            self.calls += 1
            return {"probs": None, "chosen": "A", "answer_text": "A"}
        return super().mc(question_text)


def test_a_mode_can_be_added_later_by_resume(out_dir):
    papers = load_candidate_papers(limit=N)
    backend = OracleBackend(papers, says=set())
    run_filter(backend, out_dir, limit=N, modes=["random_field", "same_field_swap"])
    calls = backend.calls
    run_filter(backend, out_dir, limit=N, modes=["random_field", "same_field_swap", "no_title"])
    assert backend.calls == calls + N * 2                    # only the new mode was asked
    mc = _lines(out_dir / MC_FILE)
    assert len(mc) == N * 3 * 2
    # the control shows exactly what random_field shows: same order, same correct letter
    by_key = {(r["paper_id"], r["mode"], r["shuffle"]): r for r in mc}
    for (pid, mode, k), r in by_key.items():
        if mode == "no_title":
            assert r["order"] == by_key[(pid, "random_field", k)]["order"]
            assert r["correct_label"] == by_key[(pid, "random_field", k)]["correct_label"]


def test_unknown_mode_is_an_error(out_dir):
    with pytest.raises(ValueError):
        run_filter(AlwaysABackend(), out_dir, limit=2, modes=["not_a_mode"])


def test_strict_split_when_title_is_needed(out_dir):
    papers = load_candidate_papers(limit=N)
    run_filter(TitleNeededBackend(papers, says=set()), out_dir, limit=N,
               modes=["random_field", "same_field_swap", "no_title"])
    df, table = summarize_old(out_dir, verbose=False)
    assert df["knows"].all()
    # "always A" cannot be right in both shuffles, so the control fails: strict knows
    assert (df["knows_strict"] == True).all()                # noqa: E712
    assert set(df["group_strict"]) == {"knows_but_cant_say"}
    assert table.loc["all", "mc_no_title_both_right_%"] == 0
    assert table.loc["all", "n_kbcs_strict"] == N


def test_strict_split_when_title_is_not_needed(out_dir):
    # The oracle is right even without the title -> surface cues -> not strict.
    papers = load_candidate_papers(limit=N)
    run_filter(OracleBackend(papers, says=set()), out_dir, limit=N,
               modes=["random_field", "same_field_swap", "no_title"])
    df, table = summarize_old(out_dir, verbose=False)
    assert df["knows"].all() and not (df["knows_strict"] == True).any()   # noqa: E712
    assert set(df["group"]) == {"knows_but_cant_say"}        # old split is unchanged
    assert set(df["group_strict"]) == {"does_not_know"}
    assert table.loc["all", "mc_no_title_both_right_%"] == 100


# ── run folders ──────────────────────────────────────────────────────────────

def test_run_folder_refuses_other_settings(out_dir):
    from elm.common.runs import RunConfigError
    run_filter(AlwaysABackend(), out_dir, limit=4, modes=["random_field"])
    n = len(_lines(out_dir / MC_FILE))
    with pytest.raises(RunConfigError, match="new --tag"):
        run_filter(AlwaysABackend(), out_dir, limit=6, modes=["random_field"])    # other limit
    assert len(_lines(out_dir / MC_FILE)) == n                                   # nothing was written
    run_filter(AlwaysABackend(), out_dir, limit=4, modes=["random_field", "no_title"])   # a new MODE is fine
    assert len(_lines(out_dir / MC_FILE)) == 2 * n


def test_openrouter_style_answers_keep_provider_and_cache_key(out_dir):
    class WithProvider(AlwaysABackend):
        def mc(self, q):
            return {**super().mc(q), "provider": "SomeHost", "cache_key": "abc"}

        def open(self, title, year):
            return {"text": "", "provider": "SomeHost", "cache_key": "def"}

    run_filter(WithProvider(), out_dir, limit=2, modes=["random_field"])
    assert all(r["provider"] == "SomeHost" and r["cache_key"] == "abc" for r in _lines(out_dir / MC_FILE))
    assert all(r["provider"] == "SomeHost" and r["cache_key"] == "def" for r in _lines(out_dir / OPEN_FILE))
    summarize_old(out_dir, verbose=False)
    from elm.common import runs
    assert runs.read_run_card(out_dir)["providers"] == {"SomeHost": 2 * 2 + 2}
