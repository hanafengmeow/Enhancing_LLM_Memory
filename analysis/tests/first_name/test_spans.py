"""spans.py: the first name of a sampled answer is its text up to the first ';' with the ';' token's log p included; an
answer without ';' that stopped adds its end token; no name (a cut single name included) or a preamble gives no first
name with the reason; a 'Surname, Given' first name is one segment; missing log p and text and tokens that disagree are refused."""

import pytest

from analysis.first_name import spans


def _row(tok, text, finish="stop", logp=-1.0, end_logp=-0.1, token_logp="auto"):
    ids = tok.encode(text)
    return {"paper_id": "p", "sample_index": 0, "text": text, "finish_reason": finish, "token_ids": ids,
            "token_logp": [logp] * len(ids) if token_logp == "auto" else token_logp, "end_logp": end_logp}


def test_the_first_name_ends_at_the_separator_whose_token_is_counted(fake_tokenizer):
    first, reason = spans.first_name_of(_row(fake_tokenizer, "Larry K. Michaelsen; Charles P. Knight"), fake_tokenizer)
    assert reason == spans.OK
    assert first == {"segment": "Larry K. Michaelsen", "logp": -4.0, "n_tokens": 4, "ended_by": "separator",
                     "tokens": tuple(fake_tokenizer.encode("Larry K. Michaelsen;"))}  # 3 words + ';'


def test_a_single_name_that_stopped_counts_its_end_token(fake_tokenizer):
    first, reason = spans.first_name_of(_row(fake_tokenizer, "J. Hollifield"), fake_tokenizer)
    assert reason == spans.OK
    assert first == {"segment": "J. Hollifield", "logp": -2.1, "n_tokens": 3, "ended_by": "end",
                     "tokens": (*fake_tokenizer.encode("J. Hollifield"), None)}


def test_a_single_name_cut_at_the_token_limit_is_no_name(fake_tokenizer):
    assert spans.first_name_of(_row(fake_tokenizer, "J. Hollifi", finish="length", end_logp=None), fake_tokenizer) == (None, spans.NO_NAME)


def test_a_text_without_separator_cut_at_the_limit_is_no_first_name(fake_tokenizer):
    """At T=1.3 a long explanation cut at 96 tokens is split by the panel at its commas into 'names': no ';' and no end
    token, so its first segment may be unfinished (found on the real data, 2026-11-04)."""
    text = "To provide accurate information about the paper, I would have accessed PubMed, Google Scholar"
    assert spans.first_name_of(_row(fake_tokenizer, text, finish="length", end_logp=None), fake_tokenizer) == (None, spans.CUT)


def test_a_surname_comma_given_first_name_is_one_segment_the_panel_splits(fake_tokenizer):
    first, reason = spans.first_name_of(_row(fake_tokenizer, "Falagas, M. E.; Ann Lee"), fake_tokenizer)
    assert reason == spans.OK and first["segment"] == "Falagas, M. E." and first["n_tokens"] == 4   # "Falagas," " M." " E." + ";"
    assert spans.is_the_first_names("Falagas, M. E.", ["Falagas", "M. E.", "Ann Lee"])
    assert not spans.is_the_first_names("The authors are: Ann Lee", ["Ann Lee", "Bo Chen"])
    assert not spans.is_the_first_names("I could not find it", [])


def test_a_first_name_before_a_separator_counts_even_when_the_answer_was_cut_later(fake_tokenizer):
    first, reason = spans.first_name_of(_row(fake_tokenizer, "J. Hollifield; Ann Lee; Bo", finish="length", end_logp=None), fake_tokenizer)
    assert reason == spans.OK and first["segment"] == "J. Hollifield"


def test_an_answer_naming_nobody_is_no_first_name(fake_tokenizer):
    row = _row(fake_tokenizer, "I could not find a paper with that title in standard academic databases.")
    assert spans.first_name_of(row, fake_tokenizer) == (None, spans.NO_NAME)


def test_a_preamble_before_the_list_is_no_first_name(fake_tokenizer):
    row = _row(fake_tokenizer, "The authors are: Larry K. Michaelsen; Charles P. Knight")
    assert spans.first_name_of(row, fake_tokenizer) == (None, spans.PREAMBLE)


def test_missing_or_short_log_p_is_refused(fake_tokenizer):
    with pytest.raises(ValueError):
        spans.first_name_of(_row(fake_tokenizer, "A Bee; C Dee", token_logp=None), fake_tokenizer)
    with pytest.raises(ValueError):
        spans.first_name_of(_row(fake_tokenizer, "A Bee; C Dee", token_logp=[-1.0]), fake_tokenizer)


def test_tokens_that_decode_to_no_separator_are_refused(fake_tokenizer):
    row = _row(fake_tokenizer, "A Bee; C Dee")
    row["token_ids"] = fake_tokenizer.encode("A Bee C Dee")
    row["token_logp"] = [-1.0] * len(row["token_ids"])
    with pytest.raises(ValueError):
        spans.first_name_of(row, fake_tokenizer)
