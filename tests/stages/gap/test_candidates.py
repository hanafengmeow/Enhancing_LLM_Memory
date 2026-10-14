"""The candidates path of the gap stage (elm.stages.gap.candidates) on the tiny random model: 20 lists +
the author_first rows + the own first name per paper, offsets that decode back to the names, resume after
a torn last line, the summary, and the entry point with its upstream check. The candidate lists are
hand-built for the papers (data/prepared/candidates.jsonl is not needed)."""

import json

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.names import initial_surname  # noqa: E402
from elm.authorship.papers import load_candidate_papers  # noqa: E402
from elm.common import runs  # noqa: E402
from elm.common.config import ConfigError, load_experiment, prepared_dir  # noqa: E402
from elm.common.files import read_jsonl  # noqa: E402
from elm.stages.filter.results import OPEN_FILE  # noqa: E402
from elm.stages.gap import candidates, pipeline  # noqa: E402
from elm.stages.gap.results import (  # noqa: E402
    AUTHOR_FIRST_KIND, BINS_FILE, CANDIDATE_KEYS, CANDIDATE_LOGP_FILE, LIST_KIND, OWN_FIRST_CANDIDATE,
    is_candidates_run, load_candidate_logp,
)

N = 3
N_LISTS = 20

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


def fake_candidates(papers: list[dict]) -> dict[str, dict]:
    """One candidates row per paper, as team_items.py writes them: the true list, 19 made-up teams of the
    same size, each true author alone."""
    rows = {}
    for p in papers:
        true = [initial_surname(a) for a in p["authors"]]
        lists = [true] + [[f"{chr(65 + k)}. Fake{j}" for j in range(len(true))] for k in range(N_LISTS - 1)]
        rows[p["paper_id"]] = {"paper_id": p["paper_id"], "lists": lists, "sources": [p["paper_id"]] + [f"s{k}" for k in range(19)],
                               "author_first": [[a] for a in true], "format": "initial_surname", "n_lists": N_LISTS,
                               "bin_window": 0}
    return rows


def own_names(papers):
    """The first paper has no own first name; the others have one."""
    return {p["paper_id"]: (None if i == 0 else f"O. Own{i}") for i, p in enumerate(papers)}


def test_texts_of_one_paper():
    row = {"lists": [["A. One", "B. Two"], ["C. Three", "D. Four"]], "author_first": [["A. One"], ["B. Two"]]}
    assert candidates.candidate_texts(row, "X. Own") == [
        (LIST_KIND, 0, "A. One; B. Two", 2), (LIST_KIND, 1, "C. Three; D. Four", 2), (LIST_KIND, -1, "X. Own;", 1),
        (AUTHOR_FIRST_KIND, 0, "A. One;", 1), (AUTHOR_FIRST_KIND, 1, "B. Two;", 1)]
    assert candidates.candidate_texts({"lists": [["A. One"]], "author_first": [["A. One"]]}, None) == [
        (LIST_KIND, 0, "A. One", 1), (AUTHOR_FIRST_KIND, 0, "A. One", 1)]           # a one-author paper: no ";"
    long = {"lists": [[f"N{i}" for i in range(9)]]}
    assert candidates.candidate_texts(long, None) == [(LIST_KIND, 0, "; ".join(f"N{i}" for i in range(8)) + "; et al.", 8)]
    own = candidates.candidate_texts(row, "The authors of this paper are not known to me")[2]
    assert own == (LIST_KIND, -1, "The authors of this paper are;", 1)                 # the own name is capped at 6 words


LONG = {"paper_id": "long9", "title": "A paper with nine authors", "year": 2019, "field": "biology", "citation_bin": "0-2",
        "authors": [f"{c}. Author{c}" for c in "ABCDEFGHI"]}


def test_a_long_list_scores_its_first_eight_names_the_same_in_gap_label_and_steer(tiny_model, tokenizer, tmp_dir):
    """Nine authors: the gap stage records 8 spans and truncated = 1 (the "et al." tokens stay in the row),
    the label margins read those 8 positions, and the steer score's baseline gives the same margins."""
    from elm.authorship.questions.open import open_messages
    from elm.llm.chat import render_chat
    from elm.stages.label.margins import paper_margins
    from elm.stages.steer import score as steer_score

    true = LONG["authors"]
    lists = [true] + [[f"{chr(74 + k)}. Fake{j}" for j in range(9)] for k in range(N_LISTS - 1)]
    cands = {"long9": {"paper_id": "long9", "lists": lists, "author_first": [[a] for a in true], "n_lists": N_LISTS}}
    out = candidates.score_candidates(tiny_model, tokenizer, tmp_dir, [LONG], cands, {"long9": "O. Own"}, batch_size=8, model_id="tiny")
    rows = load_candidate_logp(out)["long9"]
    for r in rows:
        if r["kind"] == LIST_KIND and r["candidate_index"] != OWN_FIRST_CANDIDATE:
            assert r["n_names"] == 8 == len(r["per_name_logp"]) == len(r["token_offsets"]) and r["truncated"] == 1
            assert r["text"].endswith("; et al.") and len(r["per_token_logp"]) > r["token_offsets"][-1][1]   # "et al." tokens kept, no span
        else:
            assert r["n_names"] == 1 and r["truncated"] == 0
    label = paper_margins(rows)
    prompt = render_chat(tokenizer, open_messages(LONG["title"], LONG["year"]))
    assert steer_score.names_per_candidate(cands["long9"], "O. Own") == [8] * N_LISTS + [1] * 9 + [1]
    steer = steer_score.score_paper(tiny_model, tokenizer, prompt, "long9", cands["long9"], "O. Own", [], None, batch_size=8)[0]
    assert len(steer["logp_true_per_position"]) == 8 and all(len(c) == 8 for c in steer["candidate_logp"])
    for key in ("margin_pos1", "margin_all", "margin_any_first", "own_margin"):
        assert steer[key] == pytest.approx(label[key], abs=1e-4), key


def test_rows_per_paper_offsets_and_summary(tiny_model, tokenizer, papers, tmp_dir):
    cands, own = fake_candidates(papers), own_names(papers)
    out = candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers, cands, own, batch_size=8, model_id="tiny")
    by_paper = load_candidate_logp(out)
    assert list(by_paper) == [p["paper_id"] for p in papers]
    for p in papers:
        rows = by_paper[p["paper_id"]]
        n_authors = len(p["authors"])
        lists = [r for r in rows if r["kind"] == LIST_KIND]
        firsts = [r for r in rows if r["kind"] == AUTHOR_FIRST_KIND]
        has_own = own[p["paper_id"]] is not None
        assert len(rows) == N_LISTS + has_own + n_authors and all(tuple(r) == CANDIDATE_KEYS for r in rows)
        assert [r["candidate_index"] for r in lists] == list(range(N_LISTS)) + ([OWN_FIRST_CANDIDATE] if has_own else [])
        assert [r["candidate_index"] for r in firsts] == list(range(n_authors))
        for r in rows:
            assert len(r["token_ids"]) == len(r["per_token_logp"]) > 0 and r["fallback_join"] == 0
            assert len(r["token_offsets"]) == len(r["per_name_logp"]) == r["n_names"]
            spans = [tokenizer.decode(r["token_ids"][a:b]) for a, b in r["token_offsets"]]
            assert "".join(spans) == r["text"]                                   # the offsets decode back to the text
            assert all(s.rstrip().endswith(";") for s in spans[:-1])            # the ";" stays with its name
            assert r["per_name_logp"] == pytest.approx([sum(r["per_token_logp"][a:b]) for a, b in r["token_offsets"]])
            assert all(lp < 0 for lp in r["per_token_logp"])
        true = lists[0]
        assert true["n_names"] == n_authors and true["text"] == "; ".join(initial_surname(a) for a in p["authors"])
        assert all(r["n_names"] == n_authors for r in lists[:N_LISTS])
        # one true author alone is scored as the first name of a list: the first author's row equals position 1
        assert firsts[0]["n_names"] == 1 and firsts[0]["text"] == true["text"].split("; ")[0] + ";"
        assert firsts[0]["per_name_logp"][0] == pytest.approx(true["per_name_logp"][0], abs=1e-4)
        if has_own:
            o = lists[-1]
            assert o["text"] == own[p["paper_id"]] + ";" and o["n_names"] == 1
    # the summary
    assert is_candidates_run(out) and (out / BINS_FILE).exists() and (out / "README.md").exists()
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["n_papers"] == N and card["settings"]["mode"] == "candidates"
    assert card["requests"]["ok"] == card["expected"] == {"papers": N, "rows": len(read_jsonl(out / CANDIDATE_LOGP_FILE))}
    assert len(card["result_sentences"]) == 3 and "true_pos1_logp" in (out / "README.md").read_text(encoding="utf-8")


def test_resume_after_a_torn_last_line_scores_only_the_torn_paper(tiny_model, tokenizer, papers, tmp_dir, monkeypatch, capsys):
    cands, own = fake_candidates(papers), own_names(papers)
    candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers, cands, own, batch_size=8, model_id="tiny")
    before = read_jsonl(tmp_dir / CANDIDATE_LOGP_FILE)
    text = (tmp_dir / CANDIDATE_LOGP_FILE).read_text(encoding="utf-8")
    (tmp_dir / CANDIDATE_LOGP_FILE).write_text(text[:-7], encoding="utf-8")       # the last row is torn
    scored = []
    real = candidates.candidate_logprobs
    monkeypatch.setattr(candidates, "candidate_logprobs", lambda m, t, prompt, texts, **kw: scored.append(len(texts)) or real(m, t, prompt, texts, **kw))
    candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers, cands, own, batch_size=8, model_id="tiny")
    assert "torn last line" in capsys.readouterr().out
    after = read_jsonl(tmp_dir / CANDIDATE_LOGP_FILE)
    assert len(scored) == 1 and len(after) == len(before) and after[:-1] == before[:-1]   # only the last paper again
    assert after[-1]["per_name_logp"] == pytest.approx(before[-1]["per_name_logp"], abs=1e-4)
    assert [json.loads(l)["paper_id"] for l in (tmp_dir / CANDIDATE_LOGP_FILE).read_text().splitlines()] == [r["paper_id"] for r in before]


def write_filter_run(folder, papers, own, model="Qwen/Qwen3-0.6B", status="complete"):
    folder.mkdir(parents=True)
    rows = [{"paper_id": p["paper_id"], "generated_text": "x", "names": [], "own_first_name": own[p["paper_id"]]} for p in papers]
    (folder / OPEN_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": model, "status": status,
                                                  "settings": {"mode": "measure"}}), encoding="utf-8")
    return folder


def test_run_candidates_entry_point_checks_the_filter_run_first(tiny_model, tokenizer, tmp_dir, monkeypatch):
    import elm.llm.local
    papers = load_candidate_papers(N)
    own = own_names(papers)
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr(pipeline, "load_candidates", lambda: fake_candidates(papers))
    with pytest.raises(ConfigError, match="filter-run"):
        pipeline.run_candidates(model="qwen3-0.6b", run_dir=str(tmp_dir / "x"), limit=N, filter_run=None)
    started = write_filter_run(tmp_dir / "filter_started", papers, own, status="started")
    with pytest.raises(runs.UpstreamError, match="not complete"):
        pipeline.run_candidates(model="qwen3-0.6b", run_dir=str(tmp_dir / "x"), filter_run=str(started), limit=N)
    other = write_filter_run(tmp_dir / "filter_other", papers, own, model="Qwen/Qwen3-8B")
    with pytest.raises(runs.UpstreamError, match="made with"):
        pipeline.run_candidates(model="qwen3-0.6b", run_dir=str(tmp_dir / "x"), filter_run=str(other))   # no --limit: no smoke test

    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: (tiny_model, tokenizer))
    done = write_filter_run(tmp_dir / "filter_done", papers, own)
    exp = "config/experiments/gap_v3_candidates.yaml"
    out = pipeline.run_gap(model="qwen3-0.6b", run_dir=str(tmp_dir / "gap"), filter_run=str(done), limit=N,
                           batch_size=4, experiment=exp)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["model"] == "Qwen/Qwen3-0.6B" and card["n_papers"] == N
    assert card["upstream_runs"] == [str(done.resolve())] and card["experiment"]["file"] == exp
    assert card["settings"]["limit"] == N and card["settings"]["filter_run"] == str(done.resolve())
    by_paper = load_candidate_logp(out)
    assert len(by_paper) == N and len(by_paper[papers[0]["paper_id"]]) == N_LISTS + len(papers[0]["authors"])   # no own name
    assert len(by_paper[papers[1]["paper_id"]]) == N_LISTS + 1 + len(papers[1]["authors"])


def _reopen(run_dir):
    """Mark a finished toy run as stopped mid-way, as a killed job leaves it."""
    runs.write_run_card(run_dir, status="started")


def test_a_continued_run_refuses_another_limit_filter_run_model_identity_or_upstream(tiny_model, tokenizer, papers, tmp_dir, monkeypatch):
    """The audited case: an unfinished run continued with another --limit and another --filter-run was
    accepted, its upstream replaced. Now each is refused and the stored card is left as it was."""
    from elm.llm.loading import model_identity
    cands, own = fake_candidates(papers), own_names(papers)
    first = {"upstream_runs": ["filter/run_a"]}
    candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers[:1], cands, own, batch_size=8, model_id="tiny",
                                card_fields=first, limit=1, filter_run="filter/run_a")
    card = runs.read_run_card(tmp_dir)
    assert card["settings"]["limit"] == 1 and card["settings"]["filter_run"] == "filter/run_a"
    assert {k: card["settings"][k] for k in ("model_revision", "chat_template_sha256")} == model_identity(tiny_model, tokenizer)
    assert card["settings"]["chat_template_sha256"] and card["settings"]["model_revision"] is None   # a model built in memory
    _reopen(tmp_dir)
    with pytest.raises(runs.RunConfigError, match="limit"):
        candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers, cands, own, batch_size=8, model_id="tiny",
                                    card_fields=first, limit=N, filter_run="filter/run_a")
    with pytest.raises(runs.RunConfigError, match="filter_run"):
        candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers[:1], cands, own, batch_size=8, model_id="tiny",
                                    card_fields={"upstream_runs": ["filter/run_b"]}, limit=1, filter_run="filter/run_b")
    monkeypatch.setattr(candidates, "model_identity", lambda m, t: {"model_revision": "abc123", "chat_template_sha256": "0" * 64})
    with pytest.raises(runs.RunConfigError, match="chat_template_sha256"):
        candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers[:1], cands, own, batch_size=8, model_id="tiny",
                                    card_fields=first, limit=1, filter_run="filter/run_a")
    monkeypatch.undo()
    # the same settings but other upstream runs: refused too (the card's upstream_runs are never replaced)
    with pytest.raises(runs.RunConfigError, match="never replaced"):
        candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers[:1], cands, own, batch_size=8, model_id="tiny",
                                    card_fields={"upstream_runs": ["filter/run_b"]}, limit=1, filter_run="filter/run_a")
    assert runs.read_run_card(tmp_dir)["upstream_runs"] == ["filter/run_a"] and runs.read_run_card(tmp_dir)["status"] == "started"
    # the same everything: the run continues and completes, its upstream kept
    candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers[:1], cands, own, batch_size=8, model_id="tiny",
                                card_fields=first, limit=1, filter_run="filter/run_a")
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == "complete" and card["upstream_runs"] == ["filter/run_a"]


def test_complete_needs_exactly_the_expected_papers_and_rows(tiny_model, tokenizer, papers, tmp_dir):
    """More papers or rows than planned (rows of another plan mixed in) is not complete, nor is fewer."""
    from elm.stages.gap.report import summarize_candidates
    cands, own = fake_candidates(papers), own_names(papers)
    candidates.score_candidates(tiny_model, tokenizer, tmp_dir, papers, cands, own, batch_size=8, model_id="tiny")
    card = runs.read_run_card(tmp_dir)
    n_rows = card["expected"]["rows"]
    assert card["status"] == "complete" and card["expected"]["papers"] == N
    runs.write_run_card(tmp_dir, expected={"papers": 1, "rows": n_rows})           # 3 papers written, 1 planned
    summarize_candidates(tmp_dir)
    assert runs.read_run_card(tmp_dir)["status"] == "partial"
    runs.write_run_card(tmp_dir, expected={"papers": N, "rows": n_rows - 1})       # one row more than planned
    summarize_candidates(tmp_dir)
    assert runs.read_run_card(tmp_dir)["status"] == "partial"
    runs.write_run_card(tmp_dir, expected={"papers": N + 1, "rows": n_rows + 5})   # fewer than planned
    summarize_candidates(tmp_dir)
    assert runs.read_run_card(tmp_dir)["status"] == "partial"
    runs.write_run_card(tmp_dir, expected={})                                     # no plan recorded: never complete
    summarize_candidates(tmp_dir)
    assert runs.read_run_card(tmp_dir)["status"] == "partial"
    runs.write_run_card(tmp_dir, expected={"papers": N, "rows": n_rows})
    summarize_candidates(tmp_dir)
    assert runs.read_run_card(tmp_dir)["status"] == "complete"


def test_the_experiment_file():
    exp = load_experiment("config/experiments/gap_v3_candidates.yaml", "gap")
    assert exp["model"] == "qwen3-32b" and exp["tag"] == "v3-candidates" and exp["filter_run"].startswith("filter/")
    assert exp["papers"]["limit"] is None and exp["grid"]["batch_size"] >= 1


def test_label_stage_reads_a_measure_run_and_a_candidates_run(tiny_model, tokenizer, tmp_dir, monkeypatch):
    """The contract with stages/label/: its loaders and rules work on the files as written here."""
    from elm.stages.filter.measure import run as measure
    from elm.stages.filter.measure.report import summarize_measure
    from elm.stages.filter.results import load_own_first_names
    from elm.stages.label import pipeline as label
    from elm.stages.label.results import load_labels

    papers = load_candidate_papers(N)
    items = {}
    for p in papers:                                                   # the team items, as team_items.py writes them
        true = [initial_surname(a) for a in p["authors"]]
        items[p["paper_id"]] = {"paper_id": p["paper_id"], "kind": "team", "correct_index": 0, "format": "initial_surname",
                                "options": [true] + [[f"{chr(65 + k)}. Fake{j}" for j in range(len(true))] for k in range(3)],
                                "orders": [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]}
    monkeypatch.setitem(measure.KINDS, "team", (lambda: items, measure.KINDS["team"][1]))
    f = measure.run_measure(tiny_model, tokenizer, "Qwen/Qwen3-0.6B", run_dir=tmp_dir / "filter", limit=N, batch_size=2,
                            mc_batch_size=4, noise_rerun=0, max_new_tokens=5,
                            letter_mass_min=0.0)                   # the tiny random model answers no letter: no early stop
    summarize_measure(f, verbose=False)                                # status complete
    own = load_own_first_names(f)
    g = candidates.score_candidates(tiny_model, tokenizer, tmp_dir / "gap", papers, fake_candidates(papers), own,
                                    batch_size=8, model_id="Qwen/Qwen3-0.6B", limit=N, filter_run=runs.run_ref(f))
    out = label.make(f, gap_run=g, out_dir=tmp_dir / "label")
    df = load_labels(out).set_index("paper_id")
    assert sorted(df.index) == sorted(p["paper_id"] for p in papers)
    assert set(df["recall_level"]) <= {"R0", "R1", "R2"} and df["mc_team_a"].between(0, 4).all()
    assert set(df["mc_team_outcome"]) <= {"strong", "pass", "uncertain", "fail"} and df["group"].notna().all()
    assert df[["margin_pos1", "margin_all", "margin_any_first"]].notna().all().all()
    assert df["mc_team_mass_min"].between(0, 1).all() and df["first_is_any_true"].isin([0, 1]).all()
    with_own = [pid for pid, name in own.items() if name]
    assert df.loc[with_own, "own_margin"].notna().all() and df["own_margin"].isna().sum() == N - len(with_own)
