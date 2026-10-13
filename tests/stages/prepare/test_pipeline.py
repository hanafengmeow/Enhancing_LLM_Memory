"""Step 0 entry points (elm.stages.prepare.pipeline) without network and without writing data/."""

import pytest

from elm.common.config import path, prepared_dir
from elm.stages.prepare import pipeline

needs_inputs = pytest.mark.skipif(
    not (path("old_repo") / "src").is_dir() or not (prepared_dir() / "papers_9108.csv").exists(),
    reason="needs the old team's repo and data/prepared")


@needs_inputs
def test_build_collaborator_questions_uses_only_fetched_first_authors(monkeypatch, capsys):
    from elm.authorship.papers import load_candidate_papers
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
