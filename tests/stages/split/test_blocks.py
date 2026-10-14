"""Author keys, blocks (connected components) and the leakage share (elm.stages.split.blocks)."""

import math

from elm.stages.split import blocks


def test_name_key_is_surname_and_first_initial():
    assert blocks.name_key("Yan Wang") == "wang_y" and blocks.name_key("Y. Wang") == "wang_y"
    assert blocks.name_key("R. V. D. Wijngaard") == "wijngaard_r"
    assert blocks.name_key("M. García-Tasende,") == "garciatasende_m"          # accents folded, punctuation dropped
    assert blocks.name_key("A. van der Meyden") == "meyden_a"                  # the last word, as the matcher strips particles
    assert blocks.name_key("Plato") == "plato_" and blocks.name_key("") == "" and blocks.name_key(" . ") == ""


def test_author_keys_with_and_without_the_field():
    assert blocks.author_keys(["Y. Wang", "Yan Wang", "K. Lee"], "biology") == {"wang_y|biology", "lee_k|biology"}
    assert blocks.author_keys(["Y. Wang", "K. Lee"], None) == {"wang_y", "lee_k"}
    assert blocks.author_keys([], "biology") == set()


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
