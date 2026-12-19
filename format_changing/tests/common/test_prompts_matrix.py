"""Unit tests for Track B 20-cell format matrix and unified prompt dispatcher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from format_changing.common.examples import FEWSHOT, FEWSHOT_ALT, POPQA_FEWSHOT
from format_changing.common.prompts_matrix import (
    FORBIDDEN_ITEM_KEYS,
    FORMATS,
    PAPER_ALL_CELLS,
    PAPER_CELL_ALIASES,
    PAPER_STRUCT_USER_0,
    POPQA_ALL_CELLS,
    POPQA_NL_SYSTEM,
    POPQA_STRUCT_USER_0,
    SHOTS,
    STOP_STRINGS,
    TRACK_A_ONLY_PAPER_CELLS,
    TRACK_B_CELLS,
    WRAPPERS,
    build_cell_prompt,
    check_method_item,
    json_str,
    md_cell,
    popqa_nl_user,
    prefill_0,
    shots_block,
    single_line,
    table_header,
    target_prefix,
    wiki_val,
)
from format_changing.common.prompts_minyan import (
    OPEN_SYSTEM,
    TRACK_A_POPQA_DIAG_CELLS,
    build_minyan_prompt,
    open_user_text,
)

SAMPLE_PAPER = {"paper_id": "non_example_id_002", "title": "Sample Paper", "year": 2019}
SAMPLE_POPQA = {"text_id": "popqa:42", "question": "Where was Ada Lovelace born?"}
STRUCTURED = ("kv", "json", "md_table", "wiki_infobox")


class _RecordingTokenizer:
    def __init__(self, base):
        self._base = base
        self.calls: list[list[dict]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        return self._base.apply_chat_template(messages, **kwargs)


def test_matrix_constants_and_popqa_json_parity():
    assert FORMATS == ("nl", "kv", "json", "md_table", "wiki_infobox")
    assert WRAPPERS == ("raw", "chat")
    assert SHOTS == (0, 3)
    assert len(TRACK_B_CELLS) == 20
    assert len(set(PAPER_ALL_CELLS)) == 25
    assert TRACK_A_ONLY_PAPER_CELLS == ("list3", "list3_bibnames", "bib0", "bib3", "bib3chat")
    assert POPQA_ALL_CELLS == TRACK_B_CELLS
    assert PAPER_CELL_ALIASES == {"chat0": "nl_chat_0", "chat3": "nl_chat_3"}
    assert STOP_STRINGS == {
        "nl_raw": ("\n",),
        "nl_chat": (),
        "kv": ("\n",),
        "json": ('"\n}', '",\n', '"\n', '"}'),
        "md_table": (" |\n", "|\n", "\n"),
        "wiki_infobox": ("\n}}", "\n|", "\n"),
    }
    popqa_cfg = Path(__file__).resolve().parents[3] / "popqa" / "config" / "prompts" / "open_question_elm.json"
    data = json.loads(popqa_cfg.read_text())
    assert POPQA_NL_SYSTEM == data["system"]
    assert popqa_nl_user("Test?") == data["user"].format(question="Test?")


def test_track_b_paper_all_20_cells_exact(mock_no_bos_tokenizer):
    nl_u = open_user_text("Sample Paper", 2019)
    nl_shots = "\n\n".join(
        f"{open_user_text(e['title'], e['year'])}\nAnswer: {'; '.join(e['authors'])}" for e in FEWSHOT
    )
    expected_raw = {
        "nl_raw_0": f"{nl_u}\nAnswer:",
        "nl_raw_3": f"{nl_shots}\n\n{nl_u}\nAnswer:",
        "kv_raw_0": "Title: Sample Paper\nYear: 2019\nAuthors:",
        "kv_raw_3": f"{shots_block('kv', 'paper')}\n\nTitle: Sample Paper\nYear: 2019\nAuthors:",
        "json_raw_0": '{\n  "title": "Sample Paper",\n  "year": 2019,\n  "authors": "',
        "json_raw_3": f"{shots_block('json', 'paper')}\n\n"
                      '{\n  "title": "Sample Paper",\n  "year": 2019,\n  "authors": "',
        "md_table_raw_0": "| Title | Year | Authors |\n| --- | --- | --- |\n| Sample Paper | 2019 |",
        "md_table_raw_3": f"{shots_block('md_table', 'paper')}\n| Sample Paper | 2019 |",
        "wiki_infobox_raw_0": "{{Infobox paper\n| title = Sample Paper\n| year = 2019\n| authors =",
        "wiki_infobox_raw_3": f"{shots_block('wiki_infobox', 'paper')}\n\n"
                              "{{Infobox paper\n| title = Sample Paper\n| year = 2019\n| authors =",
    }
    for cell in TRACK_B_CELLS:
        res = build_cell_prompt("paper", cell, SAMPLE_PAPER, mock_no_bos_tokenizer)
        assert res["suite"] == "track_b_paper"
        assert res["shot_set"] == ("zero_shot" if cell.endswith("_0") else "fewshot_main")
        if cell in expected_raw:
            assert res["prompt_text"] == expected_raw[cell]
            assert res["wrapper"] == "raw"
        else:
            assert res["wrapper"] == "chat"
            assert res["prompt_text"].startswith("<|system|>" + OPEN_SYSTEM)
    assert len(expected_raw["md_table_raw_3"].splitlines()) == 6


def test_track_b_popqa_all_20_cells_exact(mock_no_bos_tokenizer):
    nl_u = popqa_nl_user(SAMPLE_POPQA["question"])
    nl_shots = "\n\n".join(
        f"{popqa_nl_user(e['question'])}\nAnswer: {e['answer']}" for e in POPQA_FEWSHOT
    )
    expected_raw = {
        "nl_raw_0": f"{nl_u}\nAnswer:",
        "nl_raw_3": f"{nl_shots}\n\n{nl_u}\nAnswer:",
        "kv_raw_0": f"Question: {SAMPLE_POPQA['question']}\nAnswer:",
        "kv_raw_3": f"{shots_block('kv', 'popqa')}\n\nQuestion: {SAMPLE_POPQA['question']}\nAnswer:",
        "json_raw_0": '{\n  "question": "Where was Ada Lovelace born?",\n  "answer": "',
        "json_raw_3": f"{shots_block('json', 'popqa')}\n\n"
                      '{\n  "question": "Where was Ada Lovelace born?",\n  "answer": "',
        "md_table_raw_0": "| Question | Answer |\n| --- | --- |\n| Where was Ada Lovelace born? |",
        "md_table_raw_3": f"{shots_block('md_table', 'popqa')}\n| Where was Ada Lovelace born? |",
        "wiki_infobox_raw_0": "{{Infobox fact\n| question = Where was Ada Lovelace born?\n| answer =",
        "wiki_infobox_raw_3": f"{shots_block('wiki_infobox', 'popqa')}\n\n"
                              "{{Infobox fact\n| question = Where was Ada Lovelace born?\n| answer =",
    }
    for cell in TRACK_B_CELLS:
        res = build_cell_prompt("popqa", cell, SAMPLE_POPQA, mock_no_bos_tokenizer)
        assert res["suite"] == "track_b_popqa"
        assert res["shot_set"] == ("zero_shot" if cell.endswith("_0") else "popqa_fewshot_3")
        if cell in expected_raw:
            assert res["prompt_text"] == expected_raw[cell]
        else:
            assert res["wrapper"] == "chat"
            assert res["prompt_text"].startswith("<|system|>" + POPQA_NL_SYSTEM)
    assert len(expected_raw["md_table_raw_3"].splitlines()) == 6


def test_paper_nl_chat_matches_minyan_and_aliases(mock_no_bos_tokenizer):
    for item in (SAMPLE_PAPER, {k: FEWSHOT[1][k] for k in ("paper_id", "title", "year")}):
        for minyan_cell, matrix_cell in PAPER_CELL_ALIASES.items():
            mp, mw, ms = build_minyan_prompt(minyan_cell, item, mock_no_bos_tokenizer, task="paper")
            res = build_cell_prompt("paper", matrix_cell, item, mock_no_bos_tokenizer)
            alias_res = build_cell_prompt("paper", minyan_cell, item, mock_no_bos_tokenizer)
            assert res["prompt_text"] == mp
            assert res["wrapper"] == mw
            assert res["shot_set"] == ms
            assert res["stop_strings"] == ()
            assert alias_res == res


@pytest.mark.parametrize("task,item,system,user_0,needle", [
    ("paper", SAMPLE_PAPER, OPEN_SYSTEM, PAPER_STRUCT_USER_0, "Sample Paper"),
    ("popqa", SAMPLE_POPQA, POPQA_NL_SYSTEM, POPQA_STRUCT_USER_0, "Where was Ada Lovelace born?"),
])
def test_structured_chat_user_invariant_and_target_once(mock_no_bos_tokenizer, task, item, system, user_0, needle):
    for fmt in STRUCTURED:
        for shots in (0, 3):
            rec = _RecordingTokenizer(mock_no_bos_tokenizer)
            cell = f"{fmt}_chat_{shots}"
            res = build_cell_prompt(task, cell, item, rec)
            msgs = rec.calls[0]
            assert len(msgs) == 2
            assert msgs[0] == {"role": "system", "content": system}
            expected_user = user_0 if shots == 0 else f"{user_0}\n\nExamples:\n\n{shots_block(fmt, task)}"
            assert msgs[1] == {"role": "user", "content": expected_user}
            assert needle not in msgs[1]["content"]
            assert res["prompt_text"].endswith(prefill_0(fmt, task, item))
            assert res["prompt_text"].count(needle) == 1
            assert res["stop_strings"] == STOP_STRINGS[fmt]


def test_special_char_serialization_and_valid_json(mock_no_bos_tokenizer):
    tricky = 'A "q" \\ s \'a\' {b} }} | p\nn'
    assert single_line(tricky) == 'A "q" \\ s \'a\' {b} }} | p n'
    assert json_str(tricky) == json.dumps(tricky, ensure_ascii=False)
    assert json_str("caf\u00e9") == '"caf\u00e9"'
    assert md_cell(tricky) == 'A "q" \\ s \'a\' {b} }} \\| p n'
    assert wiki_val(tricky) == 'A "q" \\ s \'a\' {b} } } | p n'

    item = {"paper_id": "sp1", "title": tricky, "year": 2022}
    j0 = target_prefix("json", "paper", item)
    assert json.loads(j0 + 'Author A"}') == {"title": tricky, "year": 2022, "authors": "Author A"}
    for chunk in shots_block("json", "paper").split("\n\n"):
        obj = json.loads(chunk)
        assert set(obj) == {"title", "year", "authors"}
    for chunk in shots_block("json", "popqa").split("\n\n"):
        obj = json.loads(chunk)
        assert set(obj) == {"question", "answer"}
    assert table_header("paper") == "| Title | Year | Authors |\n| --- | --- | --- |"
    assert table_header("popqa") == "| Question | Answer |\n| --- | --- |"
    assert "\\|" in target_prefix("md_table", "paper", item)
    assert "} }" in target_prefix("wiki_infobox", "paper", item)
    assert len(target_prefix("kv", "paper", item).splitlines()) == 3
    res_nl = build_cell_prompt("paper", "nl_raw_0", item, mock_no_bos_tokenizer)
    assert res_nl["prompt_text"].count("\n") == 1


def test_paper_track_b_fewshot_paper_uses_bib3x1_and_semicolon(mock_no_bos_tokenizer):
    ex = FEWSHOT[0]
    item = {"paper_id": ex["paper_id"], "title": ex["title"], "year": ex["year"]}
    alt_authors = "; ".join(FEWSHOT_ALT["bib3x1"][0]["authors"])
    for fmt in FORMATS:
        res = build_cell_prompt("paper", f"{fmt}_raw_3", item, mock_no_bos_tokenizer)
        assert res["shot_set"] == "fewshot_alt_bib3x1"
        assert alt_authors in res["prompt_text"]
        assert FEWSHOT[1]["title"] not in res["prompt_text"]


def test_raw_cells_do_not_prepend_bos_and_suites_labeled(mock_bos_tokenizer):
    for cell in TRACK_B_CELLS:
        res = build_cell_prompt("paper", cell, SAMPLE_PAPER, mock_bos_tokenizer)
        if res["wrapper"] == "raw":
            assert not res["prompt_text"].startswith(mock_bos_tokenizer.bos_token)
    for cell in TRACK_A_ONLY_PAPER_CELLS:
        res = build_cell_prompt("paper", cell, SAMPLE_PAPER, mock_bos_tokenizer)
        assert res["suite"] == "track_a_paper"
    for cell in TRACK_A_POPQA_DIAG_CELLS:
        res = build_cell_prompt("popqa_diag_full", cell, SAMPLE_POPQA, mock_bos_tokenizer)
        assert res["suite"] == "minyan_popqa_diag"


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_ITEM_KEYS))
def test_forbidden_keys_refused_in_matrix(mock_no_bos_tokenizer, bad_key):
    item = dict(SAMPLE_POPQA)
    item[bad_key] = "forbidden"
    with pytest.raises(ValueError, match="forbidden keys"):
        check_method_item(item)
    with pytest.raises(ValueError, match="forbidden keys"):
        target_prefix("kv", "popqa", item)
    with pytest.raises(ValueError, match="forbidden keys"):
        prefill_0("json", "popqa", item)
    with pytest.raises(ValueError, match="forbidden keys"):
        build_cell_prompt("popqa", "json_raw_0", item, mock_no_bos_tokenizer)


@pytest.mark.parametrize("bad_cell", ["chat0", "chat3", "list3", "list3_bibnames", "bib0", "bib3", "bib3chat"])
def test_popqa_track_b_refuses_track_a_cells(mock_no_bos_tokenizer, bad_cell):
    with pytest.raises(ValueError):
        build_cell_prompt("popqa", bad_cell, SAMPLE_POPQA, mock_no_bos_tokenizer)


@pytest.mark.parametrize("bad_cell", ["nl_chat_0", "kv_raw_0", "json_chat_3", "list3_bibnames"])
def test_popqa_diag_refuses_track_b_and_bibnames(mock_no_bos_tokenizer, bad_cell):
    item = {"text_id": "popqa:1", "question": "Q?", "extracted_work": "Q"}
    with pytest.raises(ValueError):
        build_cell_prompt("popqa_diag_full", bad_cell, item, mock_no_bos_tokenizer)
    with pytest.raises(ValueError):
        build_cell_prompt("popqa_diag_author", bad_cell, item, mock_no_bos_tokenizer)
