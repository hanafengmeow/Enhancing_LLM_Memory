"""The generate path under steering (elm.stages.steer.generate) on the tiny random model: the first name
cut, answer rows with the panel and the re-run of cut-off answers with its own panel, first-name rows under the
panel's names, the baseline against a plain generation, the re-run budget checked."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.metrics.panel import panel  # noqa: E402
from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.common.config import ConfigError  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.generation import generate_batch  # noqa: E402
from elm.stages.steer import generate as gen  # noqa: E402
from elm.stages.steer.results import ANSWER_KEYS, BASELINE, FIRST_NAME_KEYS, RERUN_KEYS  # noqa: E402
from elm.stages.steer.settings import Setting, expand_grid, load_directions  # noqa: E402

REFERENCE = {"method": "c1", "aggregation": "mean"}


def test_first_name_of_and_the_rerun_budget():
    assert gen.first_name_of("S. Wu; J. Park") == "S. Wu" and gen.first_name_of(" Ann Adams\nBob") == "Ann Adams"
    assert gen.first_name_of("") == "" and gen.first_name_of(None) == ""
    assert gen.rerun_budget(None, 96) is None and gen.rerun_budget(160, 96) == 160 and gen.rerun_budget(200, 96) == 200   # any number (CFG-M2)
    for bad in (96, 50, "160", True, 1.5):
        with pytest.raises(ConfigError, match="rerun_cut_off"):
            gen.rerun_budget(bad, 96)


def test_answer_and_first_name_rows(tiny_model, tokenizer, five_papers, toy):
    papers = five_papers[:2]
    prompts = [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers]
    dirs = load_directions([str(toy.vectors)], "qwen3-0.6b", True, REFERENCE)
    s = Setting("real", "c1", "mean", 0, 1, 2.0, "p1_and_generated", 1)
    rows = gen.answer_rows(tiny_model, tokenizer, papers, prompts, s, dirs, max_new_tokens=5, batch_size=1)
    assert [tuple(r) == ANSWER_KEYS for r in rows] == [True, True]
    assert [r["setting_id"] for r in rows] == [s.setting_id] * 2 and [r["batch_id"] for r in rows] == [f"{s.setting_id}:0", f"{s.setting_id}:1"]
    assert all(r["n_tokens"] <= 5 and r["finish_reason"] in ("stop", "length") and r["parse_class"] for r in rows)
    assert all(r[k] is None for r in rows for k in RERUN_KEYS)                                   # no re-run asked
    base = gen.answer_rows(tiny_model, tokenizer, papers, prompts, None, None, max_new_tokens=5, batch_size=8)
    plain = generate_batch(tiny_model, tokenizer, prompts, 5)
    assert [r["generated_text"] for r in base] == [g.text for g in plain] and base[0]["setting_id"] == BASELINE
    assert any(r["generated_text"] != b["generated_text"] for r, b in zip(rows, base))      # the push changed something
    names = gen.first_name_rows(tiny_model, tokenizer, papers, prompts, None, None, max_new_tokens=4, batch_size=8)
    assert all(tuple(r) == FIRST_NAME_KEYS and ";" not in r["first_name"] and r["fa1"] in (0, 1) and r["first_is_any_true"] in (0, 1)
               for r in names)
    assert names[0]["first_name"] == gen.first_name_of(generate_batch(tiny_model, tokenizer, prompts[:1], 4)[0].text)
    with pytest.raises(ValueError, match="directions"):
        gen.answer_rows(tiny_model, tokenizer, papers, prompts, s, None, 5, 8)


def test_a_cut_off_answer_is_answered_again_and_scored_with_the_panel(tiny_model, tokenizer, five_papers):
    """Plan v3 section 8: an answer cut at the token limit is generated again with the larger budget; the second
    answer gets the panel's columns with ``_rerun`` (the evaluate stage reads them like the first answer's)."""
    papers = five_papers[:2]
    prompts = [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers]
    rows = gen.answer_rows(tiny_model, tokenizer, papers, prompts, None, None, max_new_tokens=3, batch_size=8, rerun_cut_off=7)
    longer = generate_batch(tiny_model, tokenizer, prompts, 7)
    cut = [i for i, r in enumerate(rows) if r["finish_reason"] == "length"]
    assert cut, "the tiny random model writes no end token in 3 tokens"
    for i, r in enumerate(rows):
        if i in cut:
            assert r["generated_text_rerun"] == longer[i].text and r["n_tokens_rerun"] == longer[i].n_tokens
            assert r["finish_reason_rerun"] == longer[i].finish_reason
            want = panel(papers[i]["authors"], longer[i].text, longer[i].finish_reason)
            assert all(r[f"{k}_rerun"] == want[k] for k in ("parse_class", "names", "m", "h", "n_names", "fa1"))
        else:
            assert all(r[k] is None for k in RERUN_KEYS)


def test_run_order_by_cell_puts_each_cell_with_its_controls_layers_coarse_to_fine():
    """The full design (user, 2026-10-18): cell by cell, every real vector then the cell's controls, the layers 0, 32,
    16, 48, 8, ... so the first hours give whole cells spread over the depth; by_setting keeps expand_grid's order."""
    grid = {"methods": ["c1"], "aggregations": ["mean", "pca"], "layers": "all", "alphas": [0.1, 0.2],
            "n_random_controls": 2, "n_shuffled_controls": 1}
    settings = expand_grid(grid, 64, {L: 0.1 for L in range(64)})
    assert gen.run_order(settings, "by_setting") == settings
    cells = gen.run_order(settings, "by_cell")
    assert sorted(s.setting_id for s in cells) == sorted(s.setting_id for s in settings)    # the same settings
    first = cells[:5]                                                                     # 2 real + 2 random + 1 shuffled
    assert {s.cell for s in first} == {first[0].cell} and [s.kind for s in first] == ["real", "real", "random", "random", "shuffled"]
    layers = list(dict.fromkeys(s.layer for s in cells))
    assert layers[:8] == [0, 32, 16, 48, 8, 24, 40, 56] and sorted(layers) == list(range(64))
    with pytest.raises(ConfigError, match="grid.order"):
        gen.run_order(settings, "by_layer")


def test_first_layers_run_before_the_rest_and_change_no_setting():
    """grid.first_layers (user, 2026-10-19: the layers next to 24 first): those layers whole, in the order given, each
    cell with its controls, then the others coarse to fine as before; the same settings; refused when a layer is not in
    the run, repeated, not a number, or with order by_setting."""
    grid = {"methods": ["c1"], "aggregations": ["mean"], "layers": [0, 8, 16, 24, 26, 32], "alphas": [0.1, 0.2],
            "n_random_controls": 1, "n_shuffled_controls": 1}
    settings = expand_grid(grid, 64, {L: 0.1 for L in range(64)})
    cells = gen.run_order(settings, "by_cell", [26, 24])
    assert sorted(s.setting_id for s in cells) == sorted(s.setting_id for s in settings)
    assert list(dict.fromkeys(s.layer for s in cells)) == [26, 24, 0, 32, 16, 8]
    first = cells[:3]                                                       # 1 real + 1 random + 1 shuffled
    assert {s.cell for s in first} == {first[0].cell} and first[0].layer == 26 and [s.kind for s in first] == ["real", "random", "shuffled"]
    assert gen.run_order(settings, "by_cell", []) == gen.run_order(settings, "by_cell")
    for bad, match in (([28], "not among"), ([26, 26], "distinct"), (["26"], "distinct"), ([True], "distinct")):
        with pytest.raises(ConfigError, match=match):
            gen.run_order(settings, "by_cell", bad)
    with pytest.raises(ConfigError, match="by_cell"):
        gen.run_order(settings, "by_setting", [26])
