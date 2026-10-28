"""The papers (from elm.authorship.papers: the loader only)."""

from __future__ import annotations

import json

import pandas as pd


def load_papers(file) -> list[dict]:
    """The papers of a copy of data/prepared/papers_9108.csv (from elm.authorship.papers.load_candidate_papers, the
    file given, no sampling)."""
    df = pd.read_csv(file, dtype={"paper_id": str})
    papers = []
    for row in df.itertuples(index=False):
        papers.append({
            "paper_id": row.paper_id, "title": row.title, "year": int(row.year),
            "field": row.field, "citations": int(row.citations),
            "citation_bin": row.citation_bin, "authors": json.loads(row.authors_json),
        })
    return papers

