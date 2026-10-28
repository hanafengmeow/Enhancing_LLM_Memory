"""The papers loader (shared_core.authorship.papers.load_papers): the copy of papers_9108.csv it is given, every row,
in file order, with the authors as a list. (CAA's tests of the candidate selection, the prepared files and the bins
were left out with that code.)"""

from pathlib import Path

from shared_core.authorship.papers import load_papers

COPY = Path(__file__).resolve().parents[2] / "data" / "inputs" / "papers_9108.csv"


def test_the_copy_gives_every_paper_with_its_authors():
    papers = load_papers(COPY)
    assert len(papers) == 9108 and len({p["paper_id"] for p in papers}) == 9108
    p = papers[0]
    assert set(p) == {"paper_id", "title", "year", "field", "citations", "citation_bin", "authors"}
    assert isinstance(p["paper_id"], str) and isinstance(p["year"], int) and isinstance(p["citations"], int)
    assert all(isinstance(q["authors"], list) and q["authors"] for q in papers)


def test_a_file_is_read_as_given_paper_ids_as_text(tmp_dir):
    f = tmp_dir / "papers.csv"
    f.write_text('paper_id,title,year,field,citations,citation_bin,authors_json\n'
                 '0042,T,2001,cs,3,3-4,"[""A. B"", ""C. D""]"\n'
                 '7,U,1999,bio,0,0-2,"[""E. F""]"\n', encoding="utf-8")
    assert load_papers(f) == [
        {"paper_id": "0042", "title": "T", "year": 2001, "field": "cs", "citations": 3, "citation_bin": "3-4",
         "authors": ["A. B", "C. D"]},
        {"paper_id": "7", "title": "U", "year": 1999, "field": "bio", "citations": 0, "citation_bin": "0-2",
         "authors": ["E. F"]}]
