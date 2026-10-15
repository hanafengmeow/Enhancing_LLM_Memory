"""Step 0 entry points (elm.stages.prepare.pipeline) without network and without writing data/: the old
collaborator questions, the plan-v3 team and coauthor builders on real papers (--limit), and the rebuild
check (the files of data/prepared/ are what the code builds, byte for byte)."""

import json

import pytest

from elm.authorship.papers import load_candidate_papers
from elm.common.config import ConfigError, load_config, path, prepared_dir
from elm.common.files import read_jsonl, sha256_file
from elm.stages.prepare import coauthor_items, pipeline
from elm.stages.prepare.coauthor_items import MC_COAUTHOR_FILE
from elm.stages.prepare.results import BUILD_CARD_FILE, coauthors_file, load_build_card, papers_file
from elm.stages.prepare.team_items import (CANDIDATE_KEYS, CANDIDATES_FILE, KIND_B, MC_TEAM_B_FILE, MC_TEAM_FILE,
                                           N_CANDIDATES, TEAM_B_ITEM_KEYS, TEAM_ITEM_KEYS)

needs_inputs = pytest.mark.skipif(
    not (path("old_repo") / "src").is_dir() or not (prepared_dir() / "papers_9108.csv").exists(),
    reason="needs the old team's repo and data/prepared")
needs_papers = pytest.mark.skipif(not papers_file().exists(), reason="data/prepared is empty")
needs_coauthors = pytest.mark.skipif(not coauthors_file().exists(), reason="data/prepared/coauthors.jsonl is not unpacked")
TEAM_FILES = [MC_TEAM_FILE, CANDIDATES_FILE, MC_TEAM_B_FILE]


@needs_inputs
def test_build_collaborator_questions_uses_only_fetched_first_authors(monkeypatch, capsys):
    papers = load_candidate_papers()
    first = papers[100]["authors"][0]

    class FakeIndex:                                          # one author "fetched", nobody else
        def cached(self, name):
            return ["Zed Qqqone", "Yan Qqqtwo", "Xia Qqqthree"] if name == first else None

    written = {}
    monkeypatch.setattr(pipeline, "make_collaborator_index", lambda *a, **k: FakeIndex())
    monkeypatch.setattr(pipeline, "write_mc_file", lambda mode, records: written.setdefault(mode, records))
    pipeline.build_collaborator_questions()
    records = written["collaborator_swap"]
    assert records and all(r["true_authors"][0] == first for r in records)
    assert "first authors with fetched co-authors: 1 of" in capsys.readouterr().out


@needs_papers
def test_build_team_questions_on_five_real_papers(tmp_dir, capsys):
    written = pipeline.build_team_questions(limit=5, out_dir=tmp_dir)
    assert [p.name for p in written] == TEAM_FILES
    items, cands = read_jsonl(tmp_dir / MC_TEAM_FILE), read_jsonl(tmp_dir / CANDIDATES_FILE)
    assert len(items) == len(cands) == 5
    for it, c in zip(items, cands):
        assert tuple(it) == TEAM_ITEM_KEYS and tuple(c) == CANDIDATE_KEYS and it["paper_id"] == c["paper_id"]
        assert c["n_lists"] == len(c["lists"]) == 1 + N_CANDIDATES and c["lists"][:4] == it["options"]
        assert all(len(o) == len(it["options"][0]) for o in it["options"] if len(it["options"][0]) <= 8)
        assert all((len(o) > 8) == (len(it["options"][0]) > 8) for o in it["options"]) or it["et_al_mismatch"]
        assert len({tuple(lst) for lst in c["lists"]}) == c["n_lists"]
    # the second draw: all five are sampled (fewer than n_papers), with new sources and lists
    second = load_config()["prepare"]["second_draw"]
    assert second["n_papers"] == 500 and second["seed"] == 42
    items_b = read_jsonl(tmp_dir / MC_TEAM_B_FILE)
    first = {it["paper_id"]: it for it in items}
    assert [it["paper_id"] for it in items_b] == [it["paper_id"] for it in items]
    for it in items_b:
        a = first[it["paper_id"]]
        assert tuple(it) == TEAM_B_ITEM_KEYS and it["kind"] == KIND_B and it["first_draw_sources"] == a["false_sources"]
        assert not set(it["false_sources"]) & set(a["false_sources"])
        assert not {tuple(o) for o in it["options"][1:]} & {tuple(o) for o in a["options"]}
    out = capsys.readouterr().out
    assert "papers: 5 | items: 5" in out and "second draw (kind team_b; n_papers 500, seed 42): sample 5 papers" in out


@needs_papers
def test_the_rebuild_check_compares_a_rebuild_with_the_kept_files_byte_for_byte(tmp_dir, capsys):
    """The mechanism on five papers: a rebuild of the same code is byte-identical and the card describes the
    kept files; a kept file changed by one byte (or missing) is reported, the card no longer describes it,
    and the script ends; the kept files and the card are never written."""
    pipeline.build_team_questions(limit=5, out_dir=tmp_dir)
    card = (tmp_dir / BUILD_CARD_FILE).read_bytes()
    assert pipeline.build_team_questions(limit=5, out_dir=tmp_dir, rebuild_check=True) == {f: True for f in TEAM_FILES}
    out = capsys.readouterr().out
    assert "mc_team.jsonl: byte-identical" in out and "(team): records the sha256 of every kept file" in out
    kept = (tmp_dir / MC_TEAM_FILE).read_bytes()
    (tmp_dir / MC_TEAM_FILE).write_bytes(kept.replace(b'"kind": "team"', b'"kind": "teem"', 1))
    with pytest.raises(SystemExit, match=r"rebuild check failed: mc_team.jsonl, the build card's mc_team.jsonl differ"):
        pipeline.build_team_questions(limit=5, out_dir=tmp_dir, rebuild_check=True)
    assert "(team): DOES NOT DESCRIBE mc_team.jsonl" in capsys.readouterr().out
    assert (tmp_dir / MC_TEAM_FILE).read_bytes() != kept and (tmp_dir / BUILD_CARD_FILE).read_bytes() == card   # untouched
    (tmp_dir / MC_TEAM_FILE).write_bytes(kept)
    (tmp_dir / CANDIDATES_FILE).unlink()
    with pytest.raises(SystemExit, match="candidates.jsonl, the build card's candidates.jsonl differ"):
        pipeline.build_team_questions(limit=5, out_dir=tmp_dir, rebuild_check=True)
    assert "candidates.jsonl: DIFFERENT (rebuilt" in capsys.readouterr().out
    (tmp_dir / BUILD_CARD_FILE).unlink()                                         # no card: reported, not refused
    with pytest.raises(SystemExit, match=r"failed: candidates.jsonl differ"):
        pipeline.build_team_questions(limit=5, out_dir=tmp_dir, rebuild_check=True)
    assert "(team): missing" in capsys.readouterr().out


@needs_papers
def test_the_build_card_records_the_settings_the_files_and_the_commit(tmp_dir):
    written = pipeline.build_team_questions(limit=5, out_dir=tmp_dir)
    card = load_build_card(tmp_dir)
    assert set(card) == {"team"}
    team = card["team"]
    assert team["limit"] == 5 and team["settings"] == {
        "seed": 42, "bins": load_config()["prepare"]["bins"], "list_cap": 8, "reuse_cap": 3, "bin_windows": [0, 1, 2, "any"],
        "n_false": 3, "n_false_lists": 19, "second_draw": {"n_papers": 500, "seed": 42}}
    assert team["outputs"] == {p.name: {"sha256": sha256_file(p), "n_lines": 5} for p in written}
    assert team["inputs"] == {"papers_9108.csv": sha256_file(papers_file())}
    assert {"built", "git_commit", "code_warning"} <= set(team) and len(team["git_commit"] or "x" * 40) == 40
    # the coauthor builder adds its own section and keeps the team's
    pipeline.write_build_card(tmp_dir, "coauthor", coauthor_items.card_settings(42), [papers_file()], written[:1], None)
    again = load_build_card(tmp_dir)
    assert again["team"] == team and again["coauthor"]["settings"] == {"seed": 42, "list_cap": 8, "n_false": 3}


def test_a_misspelt_prepare_key_is_refused(monkeypatch):
    """A typo such as ``second_draws`` would have left mc_team_b.jsonl out without a word."""
    from elm.common import config
    base = config.load_config()
    monkeypatch.setattr(pipeline, "load_config", lambda: {**base, "prepare": {**base["prepare"], "second_draws": {}}})
    with pytest.raises(ConfigError, match=r"prepare: unknown keys \['second_draws'\]"):
        pipeline.prepare_settings()
    monkeypatch.setattr(pipeline, "load_config", lambda: {**base, "prepare": {**base["prepare"], "second_draw": {"n_paper": 5}}})
    with pytest.raises(ConfigError, match=r"second_draw: unknown keys \['n_paper'\]"):
        pipeline.prepare_settings()


@pytest.mark.real_data
@needs_papers
@pytest.mark.skipif(not all((prepared_dir() / f).exists() for f in TEAM_FILES), reason="the team items are not built")
def test_the_team_files_of_data_prepared_are_what_the_code_builds():
    """The byte-for-byte rebuild of mc_team.jsonl, candidates.jsonl and mc_team_b.jsonl (all 9,108 papers,
    a few seconds): a change of the code or of base.yaml that changes an item fails here until
    data/prepared/ is rebuilt on purpose."""
    assert pipeline.build_team_questions(rebuild_check=True) == {f: True for f in TEAM_FILES}


@pytest.mark.real_data
@needs_coauthors
@pytest.mark.skipif(not (prepared_dir() / MC_COAUTHOR_FILE).exists(), reason="the coauthor items are not built")
def test_coauthor_items_of_sixty_papers_equal_their_lines_in_data_prepared(tmp_dir):
    """The coauthor items are drawn per paper (no counter), so a build of 60 papers gives exactly their lines
    of the full file: a fast byte-for-byte check of mc_coauthor.jsonl. The swap leaves every other name."""
    [written] = pipeline.build_coauthor_questions(limit=60, out_dir=tmp_dir)
    assert written.name == MC_COAUTHOR_FILE
    lines = written.read_text(encoding="utf-8").splitlines()
    kept = {json.loads(line)["paper_id"]: line
            for line in (prepared_dir() / MC_COAUTHOR_FILE).read_text(encoding="utf-8").splitlines()}
    chosen = {p["paper_id"] for p in load_candidate_papers(60)}                # the same 60 papers, evenly spaced
    assert 0 < len(lines) <= 60 and lines == [line for pid, line in kept.items() if pid in chosen]
    for r in map(json.loads, lines):
        pos = r["swap_position"] - 1
        assert all(o[:pos] + o[pos + 1:] == r["options"][0][:pos] + r["options"][0][pos + 1:] for o in r["options"][1:])
