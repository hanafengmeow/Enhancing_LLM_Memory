"""The adapter from a V2 input bundle row to a selector_v3_1 item: the split decides the part, labels and citation
stay outside the item, a missing signal stays missing."""

import copy

import pytest

from experimental.selector_v3b import adapter, contract, fixtures




def convert(row: dict, split: dict | None = None):
    return adapter.item_from_v2_bundle(row, split or fixtures.split(), **fixtures.VIEW)


def test_the_item_carries_the_key_the_metadata_and_the_pool_in_pool_order():
    row = fixtures.bundle_rows()[0]
    item, outside = convert(row)
    assert {k: item[k] for k in contract.ITEM_KEY} == {
        "task": "starts_choice", "split_version": "citation_502030_v1", "model": "tiny-model",
        "model_revision": "rev0", "k": 8, "item_id": "p-basic"}
    assert (item["block_id"], item["part"], item["pool_run"], item["greedy_origin"]) == (
        1, "build", fixtures.VIEW["pool_run"], "paper_input")
    assert [c["candidate_id"] for c in item["candidates"]] == [1, 2, 3, 4, 5, 6]
    first = item["candidates"][0]
    assert (first["text"], first["frequency"], first["support_starts"]) == ("Ann Lee", 5, [0, 1, 2, 4, 6])
    assert (first["a_score"], first["a_l_yes"], first["a_l_no"], first["a_label_mass"]) == (
        row["options"][0]["score"], row["options"][0]["l_yes"], row["options"][0]["l_no"], 0.99)
    assert outside == {"gold": ["Ann Lee", "Dee Roe"], "citation_bin": "9-16"}


def test_labels_and_citation_are_nowhere_in_the_item():
    item, _ = convert(fixtures.bundle_rows()[0])
    keys = set(item) | {k for c in item["candidates"] for k in c} | {k for i in item["incumbents"] for k in i}
    assert not keys & contract.FORBIDDEN_KEYS
    assert "Dee Roe" in [c["text"] for c in item["candidates"]]         # the pool text stays, the label goes


def test_a_span_the_bundle_could_not_align_is_none_not_zero():
    item, _ = convert(fixtures.bundle_rows()[0])
    eve = next(c for c in item["candidates"] if c["text"] == "Eve Fox")
    assert eve["has_span"] == 0
    assert all(eve[f] is None for f in adapter.SPAN_FIELDS)
    ann = item["candidates"][0]
    assert ann["has_span"] == 1 and all(ann[f] is not None for f in adapter.SPAN_FIELDS + adapter.PATH_FIELDS)


def test_support_starts_absent_from_the_bundle_stay_absent():
    row = copy.deepcopy(fixtures.bundle_rows()[0])
    for o in row["options"]:
        del o["support_starts"]
    item, _ = convert(row)
    assert all(c["support_starts"] is None for c in item["candidates"])


def test_an_answer_of_no_names_has_no_incumbent():
    item, _ = convert(fixtures.bundle_rows()[3])
    assert item["incumbents"] == [] and len(item["candidates"]) == 2


@pytest.mark.parametrize("change, error", [
    (lambda r, s: s["parts"].update({"p-basic": "tune"}), "disagrees with the split"),
    (lambda r, s: r.update(block_id=77), "block"),
    (lambda r, s: r.update(group="known"), "group"),
    (lambda r, s: r.update(paper_id="p-unlisted"), "not in the split"),
    (lambda r, s: r["options"][0].update(text="Bob Kay"), "text"),
])
def test_a_row_that_does_not_fit_its_split_or_its_pool_is_refused(change, error):
    row, split = copy.deepcopy(fixtures.bundle_rows()[0]), fixtures.split()
    change(row, split)
    with pytest.raises(contract.ContractError, match=error):
        convert(row, split)


def test_a_test_paper_is_never_converted():
    row = {**copy.deepcopy(fixtures.bundle_rows()[0]), "paper_id": "p-test", "part": "test"}
    with pytest.raises(contract.TestAccessError):
        convert(row)


def test_load_split_checks_the_hash_and_the_counts_and_separates_the_test_ids(tmp_path):
    file = tmp_path / "citation_502030_v1.csv"
    file.write_text("paper_id,block_id,citation_bin,part\na,1,0-2,build\nb,2,3-4,tune\nc,3,3-4,test\n")
    from shared_core.common.files import sha256_file
    sha = sha256_file(file)
    split = adapter.load_split(file, sha, {"build": 1, "tune": 1, "test": 1})
    assert split["version"] == "citation_502030_v1" and split["sha256"] == sha
    assert split["parts"] == {"a": "build", "b": "tune", "c": "test"} and split["test_ids"] == {"c"}
    assert split["blocks"] == {"a": 1, "b": 2, "c": 3}
    assert set(split) == {"version", "sha256", "parts", "blocks", "test_ids", "counts"}     # no citation column
    with pytest.raises(contract.ContractError, match="sha256"):
        adapter.load_split(file, "0" * 64, {"build": 1, "tune": 1, "test": 1})
    with pytest.raises(contract.ContractError, match="counts"):
        adapter.load_split(file, sha, {"build": 2, "tune": 1, "test": 1})
    file.write_text("paper_id,block_id,citation_bin,part\na,1,0-2,build\na,1,0-2,tune\n")
    with pytest.raises(contract.ContractError, match="twice"):
        adapter.load_split(file, sha256_file(file), {"build": 1, "tune": 1, "test": 0})
    file.write_text("paper_id,block_id,citation_bin,part\na,1,0-2,build\nb,1,0-2,tune\n")
    with pytest.raises(contract.ContractError, match="block"):
        adapter.load_split(file, sha256_file(file), {"build": 1, "tune": 1, "test": 0})


# -- findings of the independent review (2026-12-18) --------------------------

def test_a_span_value_under_the_flag_zero_is_a_contradiction_not_a_missing_span():
    row = copy.deepcopy(fixtures.bundle_rows()[0])
    row["options"][4]["span_logp_mean_max"] = -1.2                  # Eve Fox: has_span 0, yet a value
    with pytest.raises(contract.ContractError, match="has_span"):
        convert(row)
