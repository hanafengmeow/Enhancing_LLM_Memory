"""pipeline.py: a first_name run over a complete sample run writes the four tables with one paper row per paper, the
first names' probabilities and ratios as the worked example says, and records its inputs; the same command again does
nothing; a sample run of another model, with another paper count or answering an unknown paper, a missing label and a
wrong experiment file are refused; the data root is analysis's again after the run."""

import json
import math

import pandas as pd
import pytest
from shared_core.common.config import ConfigError, data_root, experiment
from shared_core.common.runs import UpstreamError, read_run_card

from analysis.first_name import pipeline
from analysis.first_name.results import CHAIN_BINS_FILE, CHAIN_FILE, PAPERS_FILE, SUMMARY_FILE, load_table

# The three throwaway papers (conftest): paper 0 has 11 true authors (S. Bree first), its greedy answer "Cumhur; Cem; ..."
# (6 made-up names); paper 1 has one true author, J. Hollifield, its greedy answer "Larry K. Michaelsen; ..."; paper 2's
# greedy answer is a refusal (no names).


def _answers(papers):
    p0, p1 = papers[0]["authors"], papers[1]["authors"]
    return [
        ["Cumhur; Cem; Mehmet", "Cumhur; Zeynep", f"{p0[0]}; {p0[1]}"],                   # greedy first sampled twice, true first once
        ["Larry K. Michaelsen; Charles P. Knight", f"{p1[0]}", "Ann Lee; Bo Chen"],       # true first as a single name
        ["I could not find this paper.", "Ann Lee; Bo Chen", ("Ann Lee; Bo Ch", "length")],
    ]


def test_a_run_writes_the_tables_and_the_worked_example_numbers(papers, make_sample_run, make_exp, fake_tokenizer):
    run = pipeline.run_first_name(make_exp(sample_run=make_sample_run("ok", _answers(papers))), tokenizer=fake_tokenizer)
    assert all((run / f).exists() for f in (PAPERS_FILE, CHAIN_FILE, CHAIN_BINS_FILE, SUMMARY_FILE))
    assert read_run_card(run)["status"] == "complete" and experiment() == "analysis"
    ref = f"first_name/{run.name}"
    rows = load_table(ref, PAPERS_FILE).set_index("paper_id")
    assert len(rows) == 3
    r0 = rows.loc[papers[0]["paper_id"]]
    assert r0["n_first"] == 3 and r0["n_distinct_first"] == 2 and r0["top_first"] == "Cumhur" and r0["top_first_count"] == 2
    assert r0["greedy_first"] == "Cumhur" and r0["greedy_sampled"] == 1 and r0["greedy_logp"] == -2.0   # "Cumhur" + ";"
    assert r0["true_first_sampled"] == 1 and r0["greedy_first_true_any"] == 0
    assert r0["logp_true_first"] == pytest.approx(-(len(fake_tokenizer.encode(papers[0]["authors"][0])) + 1.0))
    assert r0["log10_ratio_true_first"] == pytest.approx((r0["logp_true_first"] + 2.0) / math.log(10))
    assert r0["sampled_first_mass"] == pytest.approx(math.exp(-2.0) + math.exp(r0["logp_true_first"]))
    r1 = rows.loc[papers[1]["paper_id"]]
    assert r1["true_first_sampled"] == 1 and r1["greedy_first_is_first_author"] == 0 and r1["greedy_sampled"] == 1
    assert r1["logp_true_first"] == pytest.approx(-(len(fake_tokenizer.encode(papers[1]["authors"][0])) + 0.1))  # end token
    r2 = rows.loc[papers[2]["paper_id"]]
    assert pd.isna(r2["greedy_first"]) and r2["n_no_name"] == 1 and r2["n_first"] == 2 and r2["n_cut"] == 0   # a cut answer with ';' keeps its first name
    summary = load_table(ref, SUMMARY_FILE)
    assert summary["papers"].iloc[0] >= 1 and set(summary["citation_bin"]) >= {"all"}
    total = summary[summary["citation_bin"] == "all"]
    assert total["papers"].sum() == 3 and total["greedy_no_name"].sum() == 1 and total["greedy_first_wrong"].sum() == 2
    assert total["true_first_sampled"].sum() == 2 and total["n_ratio"].sum() == 2
    chain = load_table(ref, CHAIN_FILE)
    assert set(chain.columns) >= {"group", "papers_first_wrong", "diff_ci_low"} and chain["citation_bin"].eq("all").all()
    inputs = read_run_card(run)["inputs"]
    assert any(e["file"].endswith("samples.jsonl.gz") for e in inputs) and len(inputs) == 4


def test_the_same_command_again_does_nothing(papers, make_sample_run, make_exp, fake_tokenizer, capsys):
    exp = make_exp(sample_run=make_sample_run("again", _answers(papers)))
    run = pipeline.run_first_name(exp, tokenizer=fake_tokenizer)
    before = (run / PAPERS_FILE).read_bytes()
    assert pipeline.run_first_name(exp, tokenizer=fake_tokenizer) == run
    assert "nothing to do" in capsys.readouterr().out and (run / PAPERS_FILE).read_bytes() == before


def test_a_sample_run_of_another_model_or_paper_count_is_refused(papers, make_sample_run, make_exp, fake_tokenizer):
    with pytest.raises(UpstreamError):
        pipeline.run_first_name(make_exp(sample_run=make_sample_run("model", _answers(papers), model="qwen3-14b")), tokenizer=fake_tokenizer)
    with pytest.raises(UpstreamError):
        pipeline.run_first_name(make_exp(sample_run=make_sample_run("count", _answers(papers), n_papers=2)), tokenizer=fake_tokenizer)
    with pytest.raises(UpstreamError):
        pipeline.run_first_name(make_exp(sample_run="sample/no_such_run"), tokenizer=fake_tokenizer)
    assert experiment() == "analysis" and data_root().name == "analysis"


def test_a_paper_without_a_label_is_refused(papers, make_sample_run, make_exp, fake_tokenizer, data_root):
    f = data_root / "data" / "inputs" / "paper_labels_v3.csv"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    (data_root / "data" / "inputs" / "labels_short.csv").write_text("".join(lines[:2]), encoding="utf-8")
    with pytest.raises(UpstreamError):
        pipeline.run_first_name(make_exp(sample_run=make_sample_run("label", _answers(papers)), labels="labels_short.csv"),
                                tokenizer=fake_tokenizer)


@pytest.mark.parametrize("change", [{"sample_folder": "analysis"}, {"sample_folder": "no_such"}, {"seed": -1}, {"n_boot": 0},
                                    {"extra": 1}, {"papers": None}])
def test_a_wrong_experiment_file_is_refused(make_exp, change):
    f = make_exp(sample_run="sample/x", **change)
    if change.get("papers", "") is None:                       # the key left out
        d = json.loads(f.read_text(encoding="utf-8")); d.pop("papers"); f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ConfigError):
        pipeline.load_first_name_experiment(f)


def test_a_first_name_written_by_two_token_sequences_sums_their_probabilities(papers, fake_tokenizer):
    """The tokenizer may split one text two ways; sampling takes either, so p(text) is the sum over both paths."""
    text = "Cumhur; Cem"
    one = fake_tokenizer.encode(text)                                              # ["Cumhur", ";", " Cem"]
    two = [*fake_tokenizer.encode("Cum"), *fake_tokenizer.encode("hur"), *fake_tokenizer.encode("; Cem")]
    assert fake_tokenizer.decode(two) == text and two != one
    rows = [{"paper_id": "p", "sample_index": j, "text": text, "finish_reason": "stop", "token_ids": ids,
             "token_logp": [lp] * len(ids), "end_logp": -0.1} for j, (ids, lp) in enumerate([(one, -1.0), (two, -2.0), (one, -1.0)])]
    greedy = {"paper_id": "p", "generated_text": "Cumhur; Cem", "finish_reason": "stop", "names": ["Cumhur", "Cem"],
              "m": 0, "n_names": 2, "fa1": 0, "first_is_any_true": 0}
    row = pipeline.paper_row(papers[0], {"group": "known", "citation_bin": "0-2"}, greedy, rows, fake_tokenizer)
    assert row["n_distinct_first"] == 1 and row["n_multi_path_first"] == 1 and row["top_first_count"] == 3
    assert row["greedy_logp"] == pytest.approx(math.log(math.exp(-2.0) + math.exp(-6.0)))   # 2 tokens at -1; 3 at -2
    assert row["max_logp_spread"] == 0.0


def test_true_first_means_the_first_author_not_any_true_author(papers, fake_tokenizer):
    """A sampled first name that is a true author but not the first one counts for any_true only (the decision rests on
    the first author: 294 vs 676 known papers on the real data)."""
    second = papers[0]["authors"][1]
    rows = [{"paper_id": "p", "sample_index": 0, "text": f"{second}; Ann Lee", "finish_reason": "stop",
             "token_ids": fake_tokenizer.encode(f"{second}; Ann Lee"), "token_logp": [-1.0] * len(fake_tokenizer.encode(f"{second}; Ann Lee")), "end_logp": -0.1}]
    greedy = {"paper_id": "p", "generated_text": "Cumhur; Cem", "finish_reason": "stop", "names": ["Cumhur", "Cem"],
              "m": 0, "n_names": 2, "fa1": 0, "first_is_any_true": 0}
    row = pipeline.paper_row(papers[0], {"group": "known", "citation_bin": "0-2"}, greedy, rows, fake_tokenizer)
    assert (row["true_first_sampled"], row["n_true_first_spellings"], row["logp_true_first"]) == (0, 0, None)
    assert row["any_true_sampled"] == 1 and row["logp_any_true"] is not None
    assert row["log10_ratio_true_first"] is None and row["greedy_sampled"] == 0 and row["log10_ratio_any_true"] is None


def test_summary_shares_are_over_the_wrong_first_papers_and_thresholds_are_inclusive():
    """Worked example: 5 papers, one greedy first name true, one greedy answer without names, three wrong; of the three,
    the true first author was sampled for two, with log10 ratios exactly -1 (a tenth) and log10(0.5) (a half), and the
    third's greedy first name was never sampled."""
    def paper(**kw):
        base = {"greedy_first": "X", "greedy_first_true_any": 0, "greedy_sampled": 1, "true_first_sampled": 0,
                "any_true_sampled": 0, "log10_ratio_true_first": None}
        return {**base, **kw}
    rows = [paper(greedy_first_true_any=1), paper(greedy_first=None, greedy_first_true_any=None),
            paper(true_first_sampled=1, any_true_sampled=1, log10_ratio_true_first=-1.0),
            paper(true_first_sampled=1, any_true_sampled=1, log10_ratio_true_first=math.log10(0.5)),
            paper(greedy_sampled=0, any_true_sampled=1)]
    s = pipeline.summary_row("known", "all", rows)
    assert (s["papers"], s["greedy_first_true_any"], s["greedy_first_wrong"], s["greedy_no_name"]) == (5, 1, 3, 1)
    assert s["greedy_not_sampled"] == 1 and s["true_first_sampled"] == 2 and s["any_true_sampled"] == 3
    assert s["share_true_first_sampled"] == pytest.approx(2 / 3) and s["share_any_true_sampled"] == pytest.approx(1.0)
    assert s["n_ratio"] == 2 and s["ratio_q50"] == pytest.approx((-1.0 + math.log10(0.5)) / 2)
    assert s["share_ratio_ge_tenth"] == 1.0          # -1.0 is a tenth exactly: counted
    assert s["share_ratio_ge_half"] == 0.5           # log10(0.5) is a half exactly: counted
    assert s["share_ratio_ge_hundredth"] == 1.0


def test_logsumexp():
    assert pipeline.logsumexp([]) is None
    assert pipeline.logsumexp([math.log(0.2), math.log(0.3)]) == pytest.approx(math.log(0.5))
