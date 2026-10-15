"""Block keys, blocks (connected components) and the leakage shares (elm.stages.split.blocks)."""

import math

from elm.authorship.names import author_keys
from elm.stages.split import blocks


def test_block_keys_are_the_one_identity_key_of_the_project_scoped_to_the_field():
    assert blocks.block_keys(["Y. Wang", "Yan Wang", "K. Lee"], "biology") == {"wang_y|biology", "lee_k|biology"}
    assert blocks.block_keys([], "biology") == set()
    # names.author_keys, not a key of its own: "Wang, Yan" is Y. Wang (a last-word rule would say "yan_w"),
    # particles are stripped the matcher's way, a bare surname keeps its text, an empty name gives no key
    assert blocks.block_keys(["Wang, Yan", "A. D. de Weck", "Plato", "", " . "], "f") == {"wang_y|f", "weck_a|f", "plato_|f"}
    for name in ["Wang, Yan", "A. van der Meyden", "M. García-Tasende,", "R. V. D. Wijngaard"]:
        assert blocks.block_keys([name], "f") == {f"{k}|f" for k in author_keys([name])}
    # the shown form (DUP-C2): "Sanghyun (Hugh) Kim" is shown "S. Kim", so it shares a block with "S. Kim"
    keys = {"a": blocks.block_keys(["Sanghyun (Hugh) Kim"], "bio"), "b": blocks.block_keys(["S. Kim"], "bio"),
            "c": blocks.block_keys(["S. Hugh"], "bio")}
    b = blocks.find_blocks(keys)
    assert keys["a"] == {"kim_s|bio"} and b["a"] == b["b"] != b["c"]


def test_find_blocks_links_papers_through_any_shared_author():
    keys = {"p1": {"wang_y|bio", "lee_k|bio"}, "p2": {"lee_k|bio"}, "p3": {"park_j|bio"}, "p4": {"wang_y|chem"},
            "p5": {"park_j|bio", "costa_m|bio"}, "p6": {"costa_m|bio"}, "p7": set()}
    b = blocks.find_blocks(keys)
    assert b["p1"] == b["p2"] and b["p3"] == b["p5"] == b["p6"]
    assert len({b["p1"], b["p3"], b["p4"], b["p7"]}) == 4                        # another field: another block
    assert b["p3"] == 0 and b["p1"] == 1 and {b["p4"], b["p7"]} == {2, 3}          # numbered by size, then smallest id
    assert blocks.find_blocks(keys) == b and blocks.find_blocks({}) == {}


def test_leakage_share_counts_test_papers_sharing_a_key_with_build():
    keys = {"a": {"wang_y"}, "b": {"lee_k"}, "c": {"wang_y", "park_j"}, "d": {"costa_m"}, "e": {"lee_k"}}
    parts = {"a": "build", "b": "build", "c": "test", "d": "test", "e": "tune"}
    assert blocks.leakage_share(parts, keys) == 0.5                                # c shares wang_y with a; d does not
    assert blocks.leakage_share(parts, keys, source="build", target="tune") == 1.0
    assert math.isnan(blocks.leakage_share({"a": "build"}, keys)) and math.isnan(blocks.leakage_share({}, keys))


def test_leakage_share_negatives_uses_the_build_papers_false_lists():
    keys = {"a": {"wang_y"}, "b": {"lee_k"}, "c": {"wang_y", "park_j"}, "d": {"costa_m"}, "e": {"lee_k"}}
    parts = {"a": "build", "b": "build", "c": "test", "d": "test", "e": "tune"}
    false_keys = {"a": {"costa_m", "kim_s"}, "b": set()}                          # a's false lists name M. Costa
    neg = blocks.leakage_share(parts, keys, source_keys_of=lambda p: false_keys.get(p, set()))
    assert neg == 0.5                                                              # d, not c
    assert blocks.leakage_share(parts, keys, source_keys_of=lambda p: set()) == 0.0
