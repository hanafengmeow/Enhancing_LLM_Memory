"""The evaluate step end to end on the two tiny shard runs: the tables with the hand-computed rows of the ordinary
pool (its samples and the greedy answers are conftest.PAPERS', so the selector count's answer is known without a
model), the primary row, the experiment file's checks and the refusals."""

import csv
import json

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.evaluate.pipeline import check_primary, load_experiment, run_evaluate, score_papers
from starts_choice.evaluate.results import TABLES, load_primary, load_table, run_readme


def _table(run, name):
    with open(run / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _one(rows, **where):
    got = [r for r in rows if all(r[k] == str(v) for k, v in where.items())]
    assert len(got) == 1, (where, len(got))
    return got[0]


def test_the_test_experiment_names_the_four_shards_and_the_primary_row():
    """config/experiments/evaluate_test_v3.yaml: the primary row fixed in the design doc (starts, 8, choice, the known
    papers, every band), the 4 shards of answer_test_v3.yaml and its input."""
    from starts_choice.answer.pipeline import load_experiment as load_answer
    exp, answer = load_experiment("evaluate_test_v3.yaml"), load_answer("answer_test_v3.yaml")
    assert exp["primary"] == {"group": "known", "band": "all", "arm": "starts", "k": 8, "selector": "choice"}
    assert (exp["answer_tag"], exp["shards"], exp["part"], exp["papers"], exp["model"]) == \
        (answer["tag"], 4, answer["part"], answer["papers"], answer["model"]) and exp["n_donors"] == 5
    check_primary(exp["primary"], answer, [{"group": "known", "citation_bin": "0-2"}])       # the answer runs can give it


@pytest.mark.parametrize("change, message", [
    ({"shardz": 2}, "unknown keys"), ({"step": "answer"}, "step"), ({"shards": 0}, "shards"), ({"n_donors": True}, "n_donors"),
    ({"answer_tag": ""}, "answer_tag"), ({"model": "gpt"}, "unknown model"),
    ({"primary": {"group": "known", "band": "all", "arm": "starts", "k": 8}}, "primary names"),
    ({"primary": {"group": "known", "band": "all", "arm": "starts", "k": 8, "selector": "choice", "metric": "m"}}, "unknown keys"),
    ({"primary": {"group": "famous", "band": "all", "arm": "starts", "k": 8, "selector": "choice"}}, "unknown group"),
    ({"primary": {"group": "known", "band": "all", "arm": "cues", "k": 8, "selector": "choice"}}, "unknown group, band, arm"),
    ({"primary": {"group": "known", "band": "all", "arm": "starts", "k": 8, "selector": "longest"}}, "selector")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(evaluate_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(evaluate_exp(**change))


def test_a_missing_key_or_file_is_refused(evaluate_exp):
    with pytest.raises(ConfigError, match="missing keys \\['n_donors'\\]"):
        load_experiment(evaluate_exp(drop=("n_donors",)))
    with pytest.raises(ConfigError, match="no experiment file"):
        load_experiment("evaluate_nothing.yaml")


def test_evaluate_end_to_end_with_the_hand_computed_rows(answered, copy_root, evaluate_exp):
    run = run_evaluate(evaluate_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_e") and all((run / name).exists() for name in TABLES)
    papers, pools, summary = _table(run, "papers.csv"), _table(run, "pools.csv"), _table(run, "summary.csv")
    assert len(papers) == 6 * 2 * (4 + 3) and len(pools) == 6 * 2 * 2          # choice asked at pools of 2 only
    assert {r["selector"] for r in papers if r["k"] == "4"} == {"count", "forward_sum", "forward_mean"}

    p1 = _one(papers, paper_id="p1", arm="ordinary", k=2, selector="count")    # the README's worked example
    assert (p1["ref_m"], p1["ref_h"], p1["ref_names"], p1["ref_recall"], p1["ref_jaccard"]) == ("1", "1", "2", "0.25", "0.2")
    assert (p1["m"], p1["m_strict"], p1["h"], p1["names"], p1["recall"], p1["jaccard"]) == ("2", "2", "0", "2", "0.5", "0.5")
    assert (p1["d_m"], p1["d_h"], p1["d_recall"], p1["recovered_ids"], p1["recovered_names"], p1["lost_ids"]) == ("1", "-1", "0.25", "1", "Bo Park", "0")
    assert (p1["group"], p1["band"], p1["block_id"], p1["answer"], p1["rescued"], p1["lost"]) == ("known", "<=32", "1", "0", "0", "0")
    p2 = _one(papers, paper_id="p2", arm="ordinary", k=4, selector="count")    # 3 of 4 samples name the true author
    assert (p2["ref_m"], p2["m"], p2["rescued"], p2["recall"], p2["jaccard"]) == ("0", "1", "1", "1.0", "1.0")
    p3 = _one(papers, paper_id="p3", arm="ordinary", k=2, selector="count")    # both samples name a stranger
    assert (p3["ref_m"], p3["m"], p3["lost"], p3["lost_ids"], p3["lost_names"], p3["d_recall"]) == ("2", "0", "1", "2", "Flo Ward; Gus Hill", "-1.0")
    p4 = _one(papers, paper_id="p4", arm="ordinary", k=2, selector="count")    # the stored greedy answer is a refusal
    assert (p4["ref_m"], p4["ref_h"], p4["ref_names"], p4["m"], p4["h"], p4["group"]) == ("0", "0", "0", "0", "1", "unknown")

    known = _one(summary, group="known", band="all", arm="ordinary", k=2, selector="count")      # p1, p2, p3
    assert (known["papers"], known["ref_m_total"], known["m_total"], known["recovered_ids"], known["lost_ids"]) == ("3", "3", "2", "1", "2")
    assert (float(known["ref_m"]), float(known["m"]), float(known["d_m"])) == pytest.approx((1.0, 2 / 3, -1 / 3))
    assert (float(known["ref_recall"]), float(known["recall"])) == pytest.approx((1.25 / 3, 0.5 / 3))
    assert float(known["d_m_low"]) <= float(known["d_m"]) <= float(known["d_m_high"]) and (known["rescued"], known["lost"]) == ("0", "1")
    at4 = _one(summary, group="known", band="all", arm="ordinary", k=4, selector="count")
    assert (at4["m_total"], at4["rescued"], at4["lost"]) == ("3", "1", "1")
    assert _one(summary, group="recalled", band=">512", arm="ordinary", k=2, selector="count")["d_m"] == "0.0"     # the harm check's row
    assert {(r["group"], r["band"]) for r in summary} == {
        ("known", "all"), ("known", "<=32"), ("known", "33-512"), ("notsure", "all"), ("notsure", "33-512"), ("recalled", "all"),
        ("recalled", ">512"), ("unknown", "all"), ("unknown", "<=32"), ("all", "all"), ("all", "<=32"), ("all", "33-512"), ("all", ">512")}

    cov = _table(run, "coverage.csv")
    o2 = _one(cov, group="all", band="all", arm="ordinary", k=2)
    assert (o2["papers"], o2["covered"], o2["pool_true"], o2["ref_covered"], o2["ref_m_total"], o2["d_covered"]) == ("6", "4", "6", "3", "5", "")
    o4 = _one(cov, group="all", band="all", arm="ordinary", k=4)
    assert (o4["covered"], o4["pool_true"], float(o4["covered_share"])) == ("6", "9", 1.0)
    s2 = _one(cov, group="all", band="all", arm="starts", k=2)
    assert float(s2["d_covered"]) == pytest.approx(float(s2["covered_share"]) - 4 / 6) and s2["d_covered_low"] != ""

    donors = _one(_table(run, "donor_null.csv"), group="all", band="all", arm="ordinary", k=4)
    assert (donors["papers"], donors["papers_with_donors"]) == ("6", "5")      # p5 has no paper of its field and bin beside it
    assert (float(donors["donors"]), float(donors["donor_true"]), float(donors["donor_any"])) == pytest.approx((8 / 6, 0.2, 0.2))
    p6 = _one(pools, paper_id="p6", arm="ordinary", k=4)                         # its 4th sample names p3's author Flo Ward
    assert (p6["donors"], p6["donor_true"], p6["donor_any"], p6["pool_true"], p6["covered"]) == ("1", "1.0", "1.0", "1", "1")
    assert _one(pools, paper_id="p5", arm="ordinary", k=2)["donor_true"] == "" and _one(pools, paper_id="p1", arm="ordinary", k=2)["donors"] == "2"

    from shared_core.common.files import iter_jsonl_resume          # the choice selector returns the option the model chose,
    asked = [c for r in answered[1] for c in iter_jsonl_resume(r / "choices.jsonl")]       # whatever its place among the options
    assert len(asked) >= 4 and any(c["chosen"] != 0 for c in asked) and any(c["answer_index"][c["chosen"]] != c["answer_index"][0] for c in asked)
    for c in asked:
        arm, k = c["arm"].split("@")
        assert _one(papers, paper_id=c["paper_id"], arm=arm, k=k, selector="choice")["answer"] == str(c["answer_index"][c["chosen"]])
    assert _one(papers, paper_id="p1", arm="ordinary", k=2, selector="choice")["answer"] == "0"      # no question (one answer): the most written

    direct = _one(_table(run, "direct.csv"), group="known", band="all", k=2, selector="count")
    assert float(direct["ordinary_m"]) == pytest.approx(2 / 3)
    assert float(direct["d_m"]) == pytest.approx(float(direct["starts_m"]) - 2 / 3) and direct["papers"] == "3"

    card = read_run_card(run)
    assert card["upstream_runs"] == [f"answer/{r.name}" for r in answered[1]] == card["settings"]["answer_runs"]
    assert card["settings"]["n_papers"] == 6 and card["settings"]["seed"] == 11 and card["settings"]["incomplete_runs_ignored"] == []
    assert card["inputs"][0]["sha256"] == card["settings"]["papers_sha256"]
    primary = card["primary"]                                                    # the row the experiment file names, never the best one
    assert {k: primary[k] for k in ("group", "band", "arm", "k", "selector")} == card["settings"]["primary"]
    assert (primary["papers"], primary["ref_m_total"], primary["m_total"], primary["recovered_ids"], primary["lost_ids"]) == (3, 3, 2, 1, 2)
    assert primary["d_m"] == pytest.approx(-1 / 3) and primary["d_m_low"] == float(known["d_m_low"])
    assert load_primary(f"evaluate/{run.name}") == primary
    assert list(load_table(f"evaluate/{run.name}", "summary.csv")["k"].unique()) == [2, 4]
    assert (run / "README.md").read_text() == run_readme(card) and "| d_recall_low |" in (run / "README.md").read_text()
    assert run_evaluate(evaluate_exp()) == run                                   # complete: nothing to do


def test_the_shards_must_fit(answered, copy_root, evaluate_exp):
    """The evaluate run is refused when a shard is missing or incomplete, when the settings differ, and when the input
    file is not the one the answer runs read; nothing is written for a refused run."""
    folder = copy_root / "data" / "runs"
    with pytest.raises(UpstreamError, match="shard 1 of 4 is missing"):
        run_evaluate(evaluate_exp(shards=4))
    inputs = copy_root / "data" / "inputs" / "papers_tune.jsonl"
    text = inputs.read_text()
    inputs.write_text(text.replace("Quin Wrong", "Quin Wronger"))                # the same papers, another file
    with pytest.raises(RunConfigError, match="the answer runs read an input of sha256"):
        run_evaluate(evaluate_exp())
    inputs.write_text(text)
    with pytest.raises(RunConfigError, match="is of part 'tune'"):
        run_evaluate(evaluate_exp(part="test"))
    two = folder / "answer" / answered[1][1].name
    card = json.loads((two / "run.json").read_text())
    (two / "run.json").write_text(json.dumps({**card, "settings": {**card["settings"], "seed": 12}}))
    with pytest.raises(UpstreamError, match="differ in their settings: \\['seed'\\]"):
        run_evaluate(evaluate_exp())
    (two / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError, match="shard 2 of 2 is incomplete"):
        run_evaluate(evaluate_exp())
    assert not (folder / "evaluate").exists()


def test_a_primary_row_the_answer_runs_cannot_give_is_refused(answered, copy_root, evaluate_exp):
    row = dict(group="known", band="all", arm="starts", k=2, selector="choice")
    for change, message in (({"k": 8}, "pool size 8 is not one of"), ({"k": 4}, "asks the choice at pool size 4"),
                            ({"band": ">512"}, "no paper of group known and band >512")):
        with pytest.raises(RunConfigError, match=message):
            run_evaluate(evaluate_exp(primary={**row, **change}))
    run = run_evaluate(evaluate_exp(primary=row))
    assert read_run_card(run)["primary"]["selector"] == "choice" and read_run_card(run)["primary"]["papers"] == 3


def test_a_paper_of_an_unknown_group_is_refused(input_rows):
    rows = input_rows()
    rows[0]["group"] = "famous"
    with pytest.raises(RunConfigError, match="unknown group 'famous'"):
        score_papers(rows, {"settings": {"prefix_ks": [2], "choice_ks": [2]}, "candidates": {}, "answers": {}, "choices": {}}, 5, 11)


def test_the_unsharded_run_is_read_with_shards_one(inputs, answer_exp, evaluate_exp, tokenizer, tiny_model):
    from starts_choice.answer.pipeline import run_answer
    answer = run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)
    run = run_evaluate(evaluate_exp(shards=1))
    assert read_run_card(run)["upstream_runs"] == [f"answer/{answer.name}"]
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        run_evaluate(evaluate_exp(tag="two"))


def test_a_cut_shard_is_run_again_on_another_day_and_its_folder_is_ignored(inputs, answer_exp, evaluate_exp, tokenizer, tiny_model):
    """A job cut on an earlier day leaves an incomplete folder of that date. On the test part the shard may run again
    (only a COMPLETE run of the papers refuses a second one); the evaluate step reads the complete run, ignores the
    incomplete folder and names it in run.json."""
    from starts_choice.answer.pipeline import run_answer
    exp = answer_exp(part="test", papers="papers_test.jsonl")
    one = run_answer(exp, shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    cut = one.with_name(one.name.replace(one.name.split("_")[0], "2026-01-01"))          # the folder a cut job of shard 2 left
    cut_name = cut.name.replace("-s1of2", "-s2of2")
    cut = cut.with_name(cut_name)
    cut.mkdir()
    card = read_run_card(one)
    card["settings"] = {**card["settings"], "shard": {"k": 2, "n": 2}}
    (cut / "run.json").write_text(json.dumps({**card, "run_id": cut.name, "status": "started"}))
    two = run_answer(exp, shard=(2, 2), model=tiny_model, tokenizer=tokenizer)           # allowed: the cut run is not complete
    assert is_finished(two) and two != cut and not is_finished(cut)
    run = run_evaluate(evaluate_exp(part="test", papers="papers_test.jsonl"))
    card = read_run_card(run)
    assert card["upstream_runs"] == [f"answer/{one.name}", f"answer/{two.name}"]
    assert card["settings"]["incomplete_runs_ignored"] == [f"answer/{cut.name}"] and card["settings"]["part"] == "test"
