"""Step 0's MC items (elm.stages.prepare.items), built with the old team's read-only code."""

import json

import pytest

from elm.authorship.papers import load_eval_sample
from elm.common.config import path, prepared_dir
from elm.stages.prepare.items import FELL_BACK_KEY, MC_ITEM_KEYS, build_collaborator_items, build_mc_items

needs_old_repo = pytest.mark.skipif(not (path("old_repo") / "src").is_dir(),
                                    reason="the old team's repo is not on this machine")


@needs_old_repo
def test_collaborator_items_and_fallback():
    papers = load_eval_sample()
    chosen = [p for p in papers if len(p["authors"]) >= 3][:3]
    a, b, c = chosen
    collab = {a["authors"][0]: ["Zed Qqqone", "Yan Qqqtwo", "Xia Qqqthree", "Wim Qqqfour"],   # enough
              b["authors"][0]: ["Zed Qqqone"]}                                                # too few
    recs = build_collaborator_items(papers, chosen, collab, seed=42)                          # c: not fetched
    assert [r["paper_id"] for r in recs] == [a["paper_id"], b["paper_id"]]
    ra, rb = recs
    assert ra["mode"] == rb["mode"] == "collaborator_swap"
    assert ra["fell_back"] is False and rb["fell_back"] is True
    assert ra["options"][ra["correct_index"]] == a["authors"]
    for i, opt in enumerate(ra["options"]):
        if i != ra["correct_index"]:
            assert opt[0] == a["authors"][0]                                  # first author stays
            diff = [x for x, y in zip(opt, a["authors"]) if x != y]
            assert len(diff) == 1 and diff[0] in collab[a["authors"][0]]      # one real co-author swapped in
    assert recs == build_collaborator_items(papers, chosen, collab, seed=42)  # same every time
    assert tuple(ra) == MC_ITEM_KEYS + (FELL_BACK_KEY,)


@pytest.mark.real_data
@needs_old_repo
@pytest.mark.skipif(not (prepared_dir() / "mc_random_field.jsonl").exists(), reason="data/prepared is empty")
def test_items_rebuild_the_prepared_files_exactly():
    """The first lines of the prepared MC files come out again, key by key, from the same papers."""
    papers = load_eval_sample()
    chosen = papers[:3]
    items = build_mc_items(papers, chosen, ["random_field", "same_field_swap", "no_title"], seed=42)
    for mode, records in items.items():
        with open(prepared_dir() / f"mc_{mode}.jsonl", encoding="utf-8") as f:
            stored = [json.loads(next(f)) for _ in range(3)]
        assert records == stored, mode
        assert all(tuple(r) == MC_ITEM_KEYS for r in records)
