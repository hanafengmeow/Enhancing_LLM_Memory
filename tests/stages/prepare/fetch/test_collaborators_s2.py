"""Fetching co-authors from Semantic Scholar (elm.stages.prepare.fetch.collaborators_s2), with a fake API."""

import tempfile
from pathlib import Path

import pytest

from elm.stages.prepare.fetch.collaborators_s2 import first_authors, make_collaborator_index
from elm.authorship.distractors.old_team import import_old_team
from elm.common.config import path

needs_old_repo = pytest.mark.skipif(not (path("old_repo") / "src").is_dir(),
                                    reason="the old team's repo is not on this machine")


def test_first_authors_once_each_in_paper_order():
    papers = [{"authors": ["Ann Lee", "Bo Chen"]}, {"authors": []}, {"authors": ["Cy Dow"]}, {"authors": ["Ann Lee"]}]
    assert first_authors(papers) == ["Ann Lee", "Cy Dow"]


@needs_old_repo
def test_failed_api_calls_are_not_cached(monkeypatch):
    import_old_team()                                         # the old repo on sys.path, read-only
    import dua.recognition.collaborators as old

    class Resp:
        def __init__(self, status, data=None):
            self.status_code, self._d = status, data
        def json(self):
            return self._d

    class Session:
        headers = {}
        def __init__(self, replies):
            self.replies, self.n = replies, 0
        def get(self, url, params=None, timeout=None):
            self.n += 1
            return self.replies.pop(0) if self.replies else Resp(429)

    monkeypatch.setattr(old.time, "sleep", lambda s: None)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_s2_") as d:
        index = make_collaborator_index(Path(d))
        index._session = Session([])                          # the API refuses every call
        assert index.fetch_checked("Ann Lee") is None
        assert index.cached("Ann Lee") is None and not list(Path(d).glob("*.json"))

        index._session = Session([                            # now it answers
            Resp(200, {"data": [{"authorId": "1", "name": "Ann Lee"}]}),
            Resp(200, {"data": [{"authors": [{"authorId": "1", "name": "Ann Lee"},
                                             {"authorId": "2", "name": "Bo Chen"}]}]}),
        ])
        assert index.fetch_checked("Ann Lee") == ["Bo Chen"]
        calls = index._session.n
        assert index.fetch_checked("Ann Lee") == ["Bo Chen"] and index._session.n == calls   # from the cache
