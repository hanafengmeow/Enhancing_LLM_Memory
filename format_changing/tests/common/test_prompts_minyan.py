"""Unit tests for Track A (Minyan verbatim) prompt builders and list3_bibnames."""

from __future__ import annotations

import pytest

from format_changing.common.examples import FEWSHOT, FEWSHOT_ALT, bibtex_name
from format_changing.common.prompts_minyan import (
    FORBIDDEN_ITEM_KEYS,
    MINYAN_STOP,
    MINYAN_WRAPPER,
    OPEN_SYSTEM,
    TRACK_A_PAPER_CELLS,
    TRACK_A_POPQA_DIAG_CELLS,
    bibtex_chat_prompt,
    bibtex_fewshot_prompt,
    bibtex_prompt,
    bibtex_shots,
    build_minyan_prompt,
    chat_fewshot_prompt,
    check_method_item,
    listing_bibnames_prompt,
    listing_prompt,
    listing_record,
    open_user_text,
)

SAMPLE_PAPER = {"paper_id": "non_example_id_001", "title": "Test Title", "year": 2021}


class _RecordingTokenizer:
    """Wraps a MockTokenizer and records messages passed to apply_chat_template."""

    def __init__(self, base):
        self._base = base
        self.calls: list[list[dict]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        return self._base.apply_chat_template(messages, **kwargs)


EXPECTED_LIST3 = (
    "Title: Limits on super-resolution and how to break them\n"
    "Year: 2000\n"
    "Authors: Simon Baker, Takeo Kanade\n\n"
    "Title: Biomass-derived carbon: synthesis and applications in energy storage and conversion\n"
    "Year: 2016\n"
    "Authors: Jiang Deng, Mingming Li, Yong Wang\n\n"
    "Title: Neural Factorization Machines for Sparse Predictive Analytics\n"
    "Year: 2017\n"
    "Authors: Xiangnan He, Tat-Seng Chua\n\n"
    "Title: Test Title\n"
    "Year: 2021\n"
    "Authors:"
)

EXPECTED_LIST3_BIBNAMES = (
    "Title: Limits on super-resolution and how to break them\n"
    "Year: 2000\n"
    "Authors: Baker, Simon and Kanade, Takeo\n\n"
    "Title: Biomass-derived carbon: synthesis and applications in energy storage and conversion\n"
    "Year: 2016\n"
    "Authors: Deng, Jiang and Li, Mingming and Wang, Yong\n\n"
    "Title: Neural Factorization Machines for Sparse Predictive Analytics\n"
    "Year: 2017\n"
    "Authors: He, Xiangnan and Chua, Tat-Seng\n\n"
    "Title: Test Title\n"
    "Year: 2021\n"
    "Authors:"
)

EXPECTED_BIB0 = "@article{paper,\n  title = {Test Title},\n  year = {2021},\n  author = {"

EXPECTED_BIB_SHOTS = (
    "@article{paper1,\n"
    "  title = {Limits on super-resolution and how to break them},\n"
    "  year = {2000},\n"
    "  author = {Baker, Simon and Kanade, Takeo},\n"
    "}\n\n"
    "@article{paper2,\n"
    "  title = {Biomass-derived carbon: synthesis and applications in energy storage and conversion},\n"
    "  year = {2016},\n"
    "  author = {Deng, Jiang and Li, Mingming and Wang, Yong},\n"
    "}\n\n"
    "@article{paper3,\n"
    "  title = {Neural Factorization Machines for Sparse Predictive Analytics},\n"
    "  year = {2017},\n"
    "  author = {He, Xiangnan and Chua, Tat-Seng},\n"
    "}"
)


def test_constants_and_verbatim_strings():
    assert OPEN_SYSTEM == (
        "You are a knowledgeable assistant. Answer factually and concisely. "
        "When asked for authors, return a semicolon separated list of full names only, "
        "with no additional text."
    )
    assert open_user_text("My Paper", 1999) == (
        "Who are the authors of the paper titled 'My Paper' which was published in 1999? "
        "Return a semicolon separated list of author names only."
    )
    assert TRACK_A_PAPER_CELLS == (
        "chat0", "chat3", "list3", "list3_bibnames", "bib0", "bib3", "bib3chat",
    )
    assert TRACK_A_POPQA_DIAG_CELLS == ("chat0", "chat3", "list3", "bib0", "bib3", "bib3chat")
    assert MINYAN_STOP == {
        "chat0": (),
        "chat3": (),
        "list3": ("\n",),
        "list3_bibnames": ("\n",),
        "bib0": ("},\n", "}\n"),
        "bib3": ("},\n", "}\n"),
        "bib3chat": ("},\n", "}\n"),
    }
    assert MINYAN_WRAPPER == {
        "chat0": "chat",
        "chat3": "chat",
        "list3": "raw",
        "list3_bibnames": "raw",
        "bib0": "raw",
        "bib3": "raw",
        "bib3chat": "chat",
    }
    assert len(FORBIDDEN_ITEM_KEYS) == 20


def test_raw_templates_byte_for_byte():
    assert listing_record("A", 2001) == "Title: A\nYear: 2001\nAuthors:"
    assert listing_record("A", 2001, ["X Y", "Z W"]) == "Title: A\nYear: 2001\nAuthors: X Y, Z W"
    assert listing_prompt("Test Title", 2021) == EXPECTED_LIST3
    assert listing_bibnames_prompt("Test Title", 2021) == EXPECTED_LIST3_BIBNAMES
    assert listing_prompt("T", 2020).endswith("Authors:")
    assert listing_bibnames_prompt("T", 2020).endswith("Authors:")
    assert bibtex_prompt("Test Title", 2021) == EXPECTED_BIB0
    assert bibtex_shots() == EXPECTED_BIB_SHOTS
    assert bibtex_fewshot_prompt("Test Title", 2021) == f"{EXPECTED_BIB_SHOTS}\n\n{EXPECTED_BIB0}"


def test_chat_fewshot_has_eight_messages(mock_no_bos_tokenizer):
    rec = _RecordingTokenizer(mock_no_bos_tokenizer)
    out = chat_fewshot_prompt(rec, "Test Title", 2021)
    msgs = rec.calls[0]
    assert len(msgs) == 8
    assert msgs[0] == {"role": "system", "content": OPEN_SYSTEM}
    for i, ex in enumerate(FEWSHOT):
        assert msgs[1 + 2 * i] == {"role": "user", "content": open_user_text(ex["title"], ex["year"])}
        assert msgs[2 + 2 * i] == {"role": "assistant", "content": "; ".join(ex["authors"])}
    assert msgs[7] == {"role": "user", "content": open_user_text("Test Title", 2021)}
    assert out.endswith("<|assistant|><think>\n\n</think>\n\n")


def test_bibtex_chat_no_system_message_and_exact_wording(mock_no_bos_tokenizer):
    rec = _RecordingTokenizer(mock_no_bos_tokenizer)
    out = bibtex_chat_prompt(rec, "Test Title", 2021)
    msgs = rec.calls[0]
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    expected_user = (
        f"Here are the BibTeX entries of three papers:\n\n{EXPECTED_BIB_SHOTS}\n\n"
        "Write the BibTeX entry of the paper titled 'Test Title', which was published in 2021, in the same form."
    )
    assert msgs[0]["content"] == expected_user
    assert out.endswith(f"<|assistant|><think>\n\n</think>\n\n{EXPECTED_BIB0}")


def test_build_minyan_prompt_paper_all_cells_no_bos(mock_bos_tokenizer):
    for cell in TRACK_A_PAPER_CELLS:
        prompt, wrapper, shot_set = build_minyan_prompt(cell, SAMPLE_PAPER, mock_bos_tokenizer, task="paper")
        assert wrapper == MINYAN_WRAPPER[cell]
        if cell in ("chat0", "bib0"):
            assert shot_set == "zero_shot"
        else:
            assert shot_set == "fewshot_main"
        if wrapper == "raw":
            assert not prompt.startswith(mock_bos_tokenizer.bos_token)


@pytest.mark.parametrize("ex_idx", [0, 1, 2])
def test_fewshot_papers_switch_to_bib3x1(mock_no_bos_tokenizer, ex_idx):
    target = FEWSHOT[ex_idx]
    item = {"paper_id": target["paper_id"], "title": target["title"], "year": target["year"]}
    alt = FEWSHOT_ALT["bib3x1"]
    alt_first_bib = bibtex_name(alt[0]["authors"][0])
    for cell in ("chat3", "list3", "list3_bibnames", "bib3", "bib3chat"):
        prompt, _, shot_set = build_minyan_prompt(cell, item, mock_no_bos_tokenizer, task="paper")
        assert shot_set == "fewshot_alt_bib3x1"
        assert alt[0]["title"] in prompt
        assert FEWSHOT[(ex_idx + 1) % 3]["title"] not in prompt
        if cell in ("list3_bibnames", "bib3", "bib3chat"):
            assert alt_first_bib in prompt
    p0, _, s0 = build_minyan_prompt("chat0", item, mock_no_bos_tokenizer, task="paper")
    assert s0 == "zero_shot" and target["title"] in p0
    pb, _, sb = build_minyan_prompt("bib0", item, mock_no_bos_tokenizer, task="paper")
    assert sb == "zero_shot" and target["title"] in pb


def test_popqa_diag_full_and_author_and_empty_work(mock_no_bos_tokenizer):
    full_item = {"text_id": "popqa:1", "question": "Who is the author of Dune?"}
    for cell in TRACK_A_POPQA_DIAG_CELLS:
        prompt, wrapper, shot_set = build_minyan_prompt(cell, full_item, mock_no_bos_tokenizer, task="popqa_diag_full")
        assert wrapper == MINYAN_WRAPPER[cell]
        assert shot_set == ("zero_shot" if cell in ("chat0", "bib0") else "fewshot_main")
        if cell in ("chat0", "chat3"):
            assert "which was published in ? Return" in prompt
        elif cell == "list3":
            assert prompt.endswith("Title: Who is the author of Dune?\nYear: \nAuthors:")
        elif cell in ("bib0", "bib3"):
            assert prompt.endswith("@article{paper,\n  title = {Who is the author of Dune?},\n  year = {},\n  author = {")
        elif cell == "bib3chat":
            assert "titled 'Who is the author of Dune?', which was published in , in the same form." in prompt
            assert prompt.endswith("  year = {},\n  author = {")

    empty_item = {"text_id": "popqa:1703675", "question": "Who is the author of ?", "extracted_work": ""}
    p_list, _, _ = build_minyan_prompt("list3", empty_item, mock_no_bos_tokenizer, task="popqa_diag_author")
    assert p_list.endswith("\n\nTitle: \nYear: \nAuthors:")
    p_bib, _, _ = build_minyan_prompt("bib0", empty_item, mock_no_bos_tokenizer, task="popqa_diag_author")
    assert p_bib == "@article{paper,\n  title = {},\n  year = {},\n  author = {"
    p_chat, _, _ = build_minyan_prompt("chat0", empty_item, mock_no_bos_tokenizer, task="popqa_diag_author")
    assert "titled '' which was published in ? Return" in p_chat


def test_special_chars_unescaped_in_track_a():
    tricky = 'A "B" \\ C \'D\' {E} | F\nG'
    assert f"Title: {tricky}\nYear: 2020\nAuthors:" in listing_prompt(tricky, 2020)
    assert f"title = {{{tricky}}}," in bibtex_prompt(tricky, 2020)


@pytest.mark.parametrize("bad_key", sorted(FORBIDDEN_ITEM_KEYS))
def test_forbidden_keys_refused(mock_no_bos_tokenizer, bad_key):
    item = dict(SAMPLE_PAPER)
    item[bad_key] = "secret"
    with pytest.raises(ValueError, match="forbidden keys"):
        check_method_item(item)
    with pytest.raises(ValueError, match="forbidden keys"):
        build_minyan_prompt("bib3", item, mock_no_bos_tokenizer, task="paper")


@pytest.mark.parametrize("bad_cell", ["list3_bibnames", "nl_chat_0", "json_raw_3", "unknown"])
def test_popqa_diag_refuses_disallowed_cells(mock_no_bos_tokenizer, bad_cell):
    item = {"text_id": "popqa:1", "question": "Q?", "extracted_work": "Q"}
    for task in ("popqa_diag_full", "popqa_diag_author"):
        with pytest.raises(ValueError):
            build_minyan_prompt(bad_cell, item, mock_no_bos_tokenizer, task=task)


def test_invalid_task_and_paper_cell_refused(mock_no_bos_tokenizer):
    with pytest.raises(ValueError):
        build_minyan_prompt("json_raw_0", SAMPLE_PAPER, mock_no_bos_tokenizer, task="paper")
    with pytest.raises(ValueError):
        build_minyan_prompt("chat0", SAMPLE_PAPER, mock_no_bos_tokenizer, task="popqa")
