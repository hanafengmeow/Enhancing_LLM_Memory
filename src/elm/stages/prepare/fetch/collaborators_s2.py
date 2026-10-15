"""Fetching the co-authors of every first author from Semantic Scholar, for collaborator_swap.

Uses the old team's ``CollaboratorIndex`` (read-only import). Two API calls per
author: find the author by name, then list the co-authors of their papers.
Every answer is cached in data/prepared/collaborators_cache/ (one small JSON
file per author), so a fetch can stop and continue at any time.
"""

from __future__ import annotations

import os
from pathlib import Path

from ....common.config import ROOT, prepared_dir
from ....authorship.distractors.old_team import import_old_team

CACHE_DIR_NAME = "collaborators_cache"


def collaborators_cache_dir() -> Path:
    """data/prepared/collaborators_cache/ -- one JSON file per fetched first author."""
    return prepared_dir() / CACHE_DIR_NAME


def first_authors(papers: list[dict]) -> list[str]:
    """The first author of every paper, each name once, in paper order."""
    seen, out = set(), []
    for p in papers:
        if p["authors"] and p["authors"][0] not in seen:
            seen.add(p["authors"][0])
            out.append(p["authors"][0])
    return out


def load_s2_key() -> bool:
    """Put S2_API_KEY into the environment if PROJECT/.env has one (the old
    team's code reads it from the environment). Only that one key is taken.
    Returns True if a key is available. The key is never printed."""
    if not os.environ.get("S2_API_KEY"):
        env_file = ROOT / ".env"
        if env_file.exists():
            from dotenv import dotenv_values
            key = dotenv_values(env_file).get("S2_API_KEY")
            if key:
                os.environ["S2_API_KEY"] = key
    return bool(os.environ.get("S2_API_KEY"))


def make_collaborator_index(cache_dir: Path | None = None, min_interval: float = 0.0):
    """The old team's ``CollaboratorIndex`` (Semantic Scholar, cached on disk)
    with two small additions that do not change what is fetched:

    * ``min_interval`` seconds between API calls (be polite; avoid 429s);
    * it remembers if a call FAILED. The old ``fetch`` writes an empty result
      to the cache even when the API only refused to answer, which would turn
      a rate limit into "this author has no collaborators" for ever.
      ``fetch_checked`` removes such a cache file so the author is tried again.
    """
    import time

    import_old_team()  # puts the old repo on sys.path, read-only
    from dua.recognition.collaborators import CollaboratorIndex

    class CheckedIndex(CollaboratorIndex):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.failed_call = False
            self._last_call = 0.0

        def _get(self, url, params):
            wait = min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                result = super()._get(url, params)
            except Exception:  # noqa: BLE001 - network error counts as a failed call
                result = None
            self._last_call = time.time()
            if result is None:
                self.failed_call = True
            return result

        def fetch_checked(self, name: str) -> list[str] | None:
            """Collaborators of ``name``; None if the API failed (nothing cached)."""
            hit = self.cached(name)
            if hit is not None:
                return hit
            self.failed_call = False
            result = self.fetch(name)
            if self.failed_call:
                self._path(name).unlink(missing_ok=True)
                return None
            return result

    return CheckedIndex(cache_dir or collaborators_cache_dir())
