"""MC contrast (one_swap / all_swap) on a real paper and the tiny random model."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.questions.mc4 import join_names  # noqa: E402
from elm.llm.local import last_token_states  # noqa: E402
from elm.stages.prepare.results import load_mc_items  # noqa: E402
from elm.stages.vectors.methods import mc_contrast  # noqa: E402

N_LAYERS, HIDDEN = 3, 32
ASSISTANT_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_contrast_text_ends_with_letter(tokenizer):
    text = mc_contrast.contrast_text(tokenizer, "Question?\nAnswer:", "B")
    assert text.endswith(ASSISTANT_START + "B")


def test_mc2_contrast_texts_real_paper(tokenizer, papers):
    p = papers[0]
    item = load_mc_items(["same_field_swap"])["same_field_swap"][p["paper_id"]]
    false = mc_contrast.false_list(item)
    assert false != p["authors"] and len(false) == len(p["authors"])
    assert sum(a != b for a, b in zip(false, p["authors"])) == 1          # one name swapped
    texts = mc_contrast.mc2_contrast_texts(tokenizer, p["title"], p["year"], p["authors"], false)
    assert len(texts) == 4
    t, f = join_names(p["authors"]), join_names(false)
    for i, text in enumerate(texts):
        assert p["title"] in text and str(p["year"]) in text and text.count("<|im_start|>assistant") == 1
    assert texts[0].endswith("</think>\n\nA") and texts[1].endswith("</think>\n\nB")
    assert texts[2].endswith("</think>\n\nB") and texts[3].endswith("</think>\n\nA")
    assert f"A: {t}\nB: {f}" in texts[0] and texts[0][:-1] == texts[1][:-1]      # same question, other letter
    assert f"A: {f}\nB: {t}" in texts[2] and texts[2][:-1] == texts[3][:-1]
    all_swap = mc_contrast.false_list(load_mc_items(["random_field"])["random_field"][p["paper_id"]])
    assert not set(all_swap) & set(p["authors"])                            # every name swapped


def test_mc_diff_shape(tiny_model, tokenizer, papers):
    p = papers[0]
    item = load_mc_items(["same_field_swap"])["same_field_swap"][p["paper_id"]]
    d = mc_contrast.mc_diff(tiny_model, tokenizer, p, item)
    assert d.shape == (N_LAYERS, HIDDEN) and d.dtype == torch.float32 and torch.isfinite(d).all()
    # (h1-h2)+(h3-h4) computed one text at a time (no padding) gives the same result
    texts = mc_contrast.mc2_contrast_texts(tokenizer, p["title"], p["year"], p["authors"], mc_contrast.false_list(item))
    h = torch.cat([last_token_states(tiny_model, tokenizer, [t]) for t in texts])
    assert torch.allclose(d, (h[0] - h[1]) + (h[2] - h[3]), atol=1e-4)


def test_diff_function_reads_the_items_of_its_distractor(tiny_model, tokenizer, papers):
    diff = mc_contrast.diff_function(tiny_model, tokenizer, distractor="same_field_swap")
    assert diff(papers[0]).shape == (N_LAYERS, HIDDEN)
    assert diff({**papers[0], "paper_id": "not-a-paper"}) is None            # no item -> no diff
