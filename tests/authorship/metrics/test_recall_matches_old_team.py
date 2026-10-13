"""Regression test: our Scorer gives the old team's published counts.

The old team released the raw answers of Qwen3-32B and Mistral-Small-24B for
all 9,108 papers together with their scores (data/external/*_scored.tsv.gz).
We score the same answers again and compare (M, H, U) and HR2.

They agree on every paper except 12. In those 12 the OLD run had a wrong
gold list: it re-split the gold author string with the name splitter and got
the wrong number of authors (column ``n_gt_authors``). We use the JSON author
list from eval_sample_9108.csv.gz, so we do not have that problem.

Uses only files inside data/external; the old repo is not needed.
"""

import pandas as pd
import pytest

from elm.authorship.metrics.recall import Scorer
from elm.authorship.papers import load_eval_sample
from elm.common.config import path

FILES = ["qwen3_32b_open_recall_scored.tsv.gz", "mistral_small_24b_open_recall_scored.tsv.gz"]
N_OLD_GOLD_ERRORS = 12  # papers whose gold list the old run split wrongly


@pytest.fixture(scope="module")
def gold():
    return {p["paper_id"]: p["authors"] for p in load_eval_sample()}


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


@pytest.mark.parametrize("name", FILES)
def test_counts_match_released_scores(name, gold, scorer):
    df = pd.read_csv(path("external") / name, sep="\t", dtype={"paper_id": str}, keep_default_na=False)
    assert len(df) == 9108

    n_old_gold_errors = 0
    wrong = []
    for r in df.itertuples(index=False):
        g = gold[r.paper_id]
        if len(g) != int(r.n_gt_authors):
            n_old_gold_errors += 1      # old gold list was mis-split: not comparable
            continue
        s = scorer.score(g, r.generated_text)
        ours = (s["m"], s["h"], s["u"])
        theirs = (int(r.n_match), int(r.n_hal), int(r.n_unretr))
        if ours != theirs or abs(s["hr2"] - float(r.hr2)) > 1e-5:
            wrong.append((r.paper_id, ours, theirs))

    assert n_old_gold_errors == N_OLD_GOLD_ERRORS
    assert wrong == [], f"{len(wrong)} papers scored differently, e.g. {wrong[:3]}"
