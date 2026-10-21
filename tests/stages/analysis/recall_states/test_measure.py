"""E6's GPU part (recall_states/measure.py) on the tiny model: the row of a mixed answer (the title's tokens, each
name's tokens, the three positions: before = the token before the name, first, last; the token count against the
filter run's), the shapes and dtypes of the tensors (bfloat16, the model's dtype), the lens log p at the last layer
against a direct forward pass, and the stored files (a round trip; a value that is not finite is refused; a failed
save leaves no temporary file; files that do not belong together are refused)."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

from collections import Counter  # noqa: E402

from elm.stages.analysis.recall_states import measure  # noqa: E402
from elm.stages.analysis.recall_states.names import CHUNK, MADE_UP, TRUE, VERBATIM, labelled_names, surname_counts  # noqa: E402
from elm.stages.analysis.results import E6_NAME_COLUMNS  # noqa: E402
from elm.stages.filter.results import open_prompt  # noqa: E402

N_LAYERS, HIDDEN, N_HEADS = 3, 32, 2
PAPER = {"paper_id": "p1", "title": "A Study of Something", "year": 2015, "citation_bin": "0-2", "group": "known",
         "authors": ["Ann Adams", "Bob Brown"]}
TEXT = "A. Adams; Xavier Xu; Brown"
SURNAMES = surname_counts([PAPER])           # the counts over the papers, the paper's own authors among them


def plan_of(tokenizer, paper=PAPER, text=TEXT, counts=None, n_tokens=None):
    names, _ = labelled_names(paper["authors"], text)
    return measure.plan_row(tokenizer, paper, text, names, counts if counts is not None else _counts(), n_tokens)


def _counts():
    return {"n_papers_no_title": 0, "n_fallback": 0, "n_no_token": 0, "n_retokenised": 0}


def test_plan_row_locates_the_title_and_each_name(tokenizer):
    counts = _counts()
    plan = plan_of(tokenizer, counts=counts)
    assert plan is not None and counts == _counts() and not plan.retokenised
    assert tokenizer.decode(plan.ids[plan.title_span[0]:plan.title_span[1]]).strip("' ") == PAPER["title"]
    assert plan.title_span[1] <= plan.n_prompt
    assert [n.kind for n in plan.names] == [TRUE, MADE_UP]
    first, last = plan.spans[0]
    assert tokenizer.decode(plan.ids[first:last + 1]) == "A. Adams" and first == plan.n_prompt       # the answer's first token
    first2, last2 = plan.spans[1]
    assert tokenizer.decode(plan.ids[first2:last2 + 1]) == " Xavier Xu" and tokenizer.decode([plan.ids[first2 - 1]]) == ";"
    assert plan.first_ids == [plan.ids[first], plan.ids[first2]]
    assert plan.positions() == [first - 1, first, last, first2 - 1, first2, last2]          # before, first, last per name
    assert tokenizer.decode(plan.ids[:plan.n_prompt]) == open_prompt(tokenizer, PAPER["title"], PAPER["year"])


def test_the_token_count_is_compared_with_the_filter_runs(tokenizer):
    """The filter run stored the answer's token count (n_tokens, the stop token left out): a row whose re-tokenised
    count equals it is not flagged; one that differs is (retokenised, n_retokenised); None is not compared."""
    n_answer = len(plan_of(tokenizer).ids) - plan_of(tokenizer).n_prompt
    counts = _counts()
    assert not plan_of(tokenizer, counts=counts, n_tokens=n_answer).retokenised and counts["n_retokenised"] == 0
    plan = plan_of(tokenizer, counts=counts, n_tokens=n_answer + 1)
    assert plan.retokenised and counts["n_retokenised"] == 1
    assert measure.name_rows(tokenizer, plan, SURNAMES)[0]["retokenised"] == 1
    assert not plan_of(tokenizer, n_tokens=None).retokenised


def test_a_paper_whose_title_is_not_in_the_prompt_is_left_out(tokenizer):
    counts = _counts()
    assert plan_of(tokenizer, paper={**PAPER, "title": ""}, counts=counts) is None and counts["n_papers_no_title"] == 1


def test_measure_shapes_dtypes_and_the_lens_at_the_last_layer(tiny_model, tokenizer):
    other = {**PAPER, "paper_id": "p2", "title": "Another Paper on Things", "authors": ["Cy Clark"]}
    plans = [plan_of(tokenizer), plan_of(tokenizer, paper=other, text="Clark, Cy; Dee Dunn; Eve Ess")]   # the first name rewritten
    table, tensors = measure.measure(tiny_model, tokenizer, plans, Counter({"adams": 3, "xu": 1, "clark": 1}), batch_size=2)
    assert list(table.columns) == list(E6_NAME_COLUMNS) and len(table) == 5
    assert table["paper_id"].tolist() == ["p1", "p1", "p2", "p2", "p2"] and table["name_index"].tolist() == [0, 1, 0, 1, 2]
    assert table["kind"].tolist() == [TRUE, MADE_UP, TRUE, MADE_UP, MADE_UP] == table["panel_kind"].tolist()   # the panel's
    assert table["span_kind"].tolist() == [VERBATIM, VERBATIM, CHUNK, VERBATIM, VERBATIM] and table["retokenised"].tolist() == [0] * 5
    assert table["surname_count"].tolist() == [2, 1, 0, 0, 0] and table["position"].tolist() == [1, 2, 1, 2, 3]   # own authors out
    assert table["true_author"].tolist()[:2] == ["Ann Adams", ""] and table["first_author_full_name"].tolist() == [1, 1, 1, 1, 1]
    assert table["before_token"].tolist()[1] == ";" and table["first_token"].tolist()[1] == " Xavier"
    assert table["token_start"].tolist()[0] == 0 and table["n_prompt_tokens"].tolist()[0] == plans[0].n_prompt
    assert tensors["hidden"].shape == (5, 3, N_LAYERS, HIDDEN) and tensors["hidden"].dtype == torch.bfloat16 == measure.HIDDEN_DTYPE
    assert tensors["attention"].shape == (5, 3, N_LAYERS, N_HEADS) and tensors["attention"].dtype == torch.bfloat16
    for k in measure.LENS_TENSORS.values():
        assert tensors[k].shape == (5, N_LAYERS), k
    assert measure.TENSOR_KEYS == ("hidden", "attention", "lens_rank", "lens_logp", "entropy")
    assert tensors["lens_rank"].dtype == torch.int32 and tensors["paper_ids"] == table["paper_id"].tolist()
    assert ((tensors["attention"].float() >= 0) & (tensors["attention"].float() <= 1.01)).all()
    # the lens at the last layer, at the position before a name, is the model's own log p of the name's first token
    plan = plans[0]
    with torch.no_grad():
        logits = tiny_model(input_ids=torch.tensor([plan.ids])).logits[0].float()
    for k, ((first, _), first_id) in enumerate(zip(plan.spans, plan.first_ids)):
        logp = torch.log_softmax(logits[first - 1], dim=-1)[first_id].item()
        assert tensors["lens_logp"][k, -1].item() == pytest.approx(logp, abs=1e-3)
        assert tensors["entropy"][k, -1].item() == pytest.approx(float(-(logits[first - 1].log_softmax(-1).exp() * logits[first - 1].log_softmax(-1)).sum()), abs=1e-3)


def test_save_and_load_states_round_trip_and_refuse_mismatched_files(tiny_model, tokenizer, tmp_dir):
    plans = [plan_of(tokenizer)]
    table, tensors = measure.measure(tiny_model, tokenizer, plans, SURNAMES, batch_size=1)
    assert not measure.has_states(tmp_dir)
    files = measure.save_states(tmp_dir, table, tensors)
    assert measure.has_states(tmp_dir) and set(files) == {"names", "hidden", "readouts"}
    back, loaded = measure.load_states(tmp_dir)
    assert back["name"].tolist() == table["name"].tolist() and back["true_author"].tolist() == ["Ann Adams", ""]
    assert torch.equal(loaded["hidden"], tensors["hidden"]) and torch.equal(loaded["attention"], tensors["attention"])
    assert torch.equal(loaded["lens_rank"], tensors["lens_rank"]) and loaded["read_at"] == list(measure.READ_AT)
    assert not list(tmp_dir.glob(".*.tmp"))
    back.iloc[::-1].to_csv(files["names"], index=False)                   # the table no longer matches the tensors' index
    with pytest.raises(ValueError, match="disagree"):
        measure.load_states(tmp_dir)
    files["hidden"].unlink()
    with pytest.raises(ValueError, match="missing"):
        measure.load_states(tmp_dir)


def test_a_value_that_is_not_finite_is_refused_and_a_failed_save_leaves_nothing(tiny_model, tokenizer, tmp_dir, monkeypatch):
    """An overflow (float16 would cap at 65,504) or a NaN would make a layer's probe NaN and the stored tensor
    unrepairable: the saver names the tensor, the name, the position and the layer and writes no file."""
    table, tensors = measure.measure(tiny_model, tokenizer, [plan_of(tokenizer)], SURNAMES, batch_size=1)
    bad = {**tensors, "hidden": tensors["hidden"].clone()}
    bad["hidden"][1, 2, 0, 5] = float("inf")
    with pytest.raises(ValueError, match="hidden .* name 1, position last, layer 0"):
        measure.save_states(tmp_dir, table, bad)
    bad = {**tensors, "entropy": tensors["entropy"].clone()}
    bad["entropy"][0, 2] = float("nan")
    with pytest.raises(ValueError, match="entropy .* name 0, layer 2"):
        measure.save_states(tmp_dir, table, bad)
    assert not any(tmp_dir.iterdir())
    measure.check_finite(tensors)                                        # the real ones pass
    bf16 = {**tensors, "hidden": tensors["hidden"].clone()}
    bf16["hidden"][0, 0, 1, 3] = float("nan")                           # tested in bfloat16 itself, no float32 copy
    assert bf16["hidden"].dtype == torch.bfloat16
    with pytest.raises(ValueError, match="hidden .* name 0, position before, layer 1"):
        measure.check_finite(bf16)

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError, match="disk full"):
        measure.save_states(tmp_dir, table, tensors)
    assert not any(tmp_dir.iterdir()), list(tmp_dir.iterdir())           # no .tmp, no half-written file
