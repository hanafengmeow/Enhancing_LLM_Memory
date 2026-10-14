"""C1 = CAA (elm.stages.vectors.methods.mc_contrast) on real team items and the tiny random model: the 12 texts,
the letter read at the last token, pos / neg against single runs, the difference formula."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.names import shown_names  # noqa: E402
from elm.llm.states import hidden_states_at  # noqa: E402
from elm.stages.vectors.methods import mc_contrast  # noqa: E402

N_LAYERS, HIDDEN = 3, 32
ASSISTANT_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_contrast_texts_write_the_letter_after_the_options_as_the_measure_run_shows_them(tokenizer, five_papers, team_items):
    p = five_papers[0]
    item = team_items[0][p["paper_id"]]
    true, falses = item["options"][0], mc_contrast.false_lists(item)
    assert len(falses) == 3 and all(len(f) == len(true) for f in falses)
    texts = mc_contrast.contrast_texts(tokenizer, p["title"], p["year"], true, falses[0])
    assert len(texts) == 4 and all(text.count("<|im_start|>assistant") == 1 for text in texts)
    assert texts[0].endswith(ASSISTANT_START + "A") and texts[1].endswith(ASSISTANT_START + "B")
    assert texts[2].endswith(ASSISTANT_START + "B") and texts[3].endswith(ASSISTANT_START + "A")
    assert texts[0][:-1] == texts[1][:-1] and texts[2][:-1] == texts[3][:-1]          # same question, other letter
    t, f = ", ".join(shown_names(true)), ", ".join(shown_names(falses[0]))
    assert f"A: {t}\nB: {f}" in texts[0] and f"A: {f}\nB: {t}" in texts[2] and p["title"] in texts[0]
    assert ";" not in t                                   # the question joins with ", ", like the measure run


def test_contrast_reads_the_letter_and_equals_single_runs(tiny_model, tokenizer, five_papers, team_items):
    p = five_papers[0]
    item = team_items[0][p["paper_id"]]
    c = mc_contrast.contrast(tiny_model, tokenizer, p, item)
    assert c["pos"].shape == c["neg"].shape == (N_LAYERS, HIDDEN) and c["fallback"] == 0
    assert c["pos"].dtype == torch.float32 and torch.isfinite(c["pos"]).all()
    diffs = []
    for false in mc_contrast.false_lists(item):
        texts = mc_contrast.contrast_texts(tokenizer, p["title"], p["year"], item["options"][0], false)
        h = torch.stack([hidden_states_at(tiny_model, tokenizer, [t])[0][0] for t in texts])   # one text at a time
        diffs.append((h[0] - h[1]) + (h[2] - h[3]))
    paper_diff = torch.stack(diffs).mean(dim=0)
    assert torch.allclose(mc_contrast.DIFF_SCALE * (c["pos"] - c["neg"]), paper_diff, atol=1e-4)
    assert mc_contrast.contrast(tiny_model, tokenizer, p, item, batch_size=5)["pos"].allclose(c["pos"], atol=1e-4)


def test_contrast_function_needs_an_item(tiny_model, tokenizer, five_papers, team_items):
    fn = mc_contrast.contrast_function(tiny_model, tokenizer, team_items[0])
    assert fn(five_papers[1])["pos"].shape == (N_LAYERS, HIDDEN)
    assert fn({**five_papers[1], "paper_id": "not-a-paper"}) is None
