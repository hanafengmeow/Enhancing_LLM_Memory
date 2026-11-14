"""The tune step end to end on the tiny model: the answers run's rows, a killed run resumed to the same rows, shards merged
to the unsharded run's answers, the summary run, and the refusals."""

import pytest
import yaml

torch = pytest.importorskip("torch")

from shared_core.common.config import ConfigError  # noqa: E402
from shared_core.common.files import read_jsonl  # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card  # noqa: E402

import bipo.tune.pipeline as pipeline  # noqa: E402
from bipo.train.pipeline import run_train  # noqa: E402
from bipo.tune.pipeline import merge_tune, run_tune, summarize_tune  # noqa: E402
from bipo.tune.results import ANSWERS_FILE, load_answers, load_summary  # noqa: E402

TRAIN = {"description": "d", "step": "train", "model": "qwen3-32b", "tag": "t", "pairs": "pairs_build.jsonl",
         "eval_pairs": "pairs_tune.jsonl", "caa_vector": None, "groups": ["known"], "eval_groups": ["known"],
         "version": "rewritten", "layer": 1, "positions": "all", "beta": 0.1, "learning_rate": 0.05, "weight_decay": 0.05,
         "adam_betas": [0.9, 0.999], "adam_epsilon": 1.0e-8, "warmup_steps": 1, "max_grad_norm": 1.0, "batch_size": 2,
         "eval_batch_size": 4, "epochs": 2, "seed": 11, "wandb": None}
TUNE = {"description": "d", "step": "tune", "part": "tune", "model": "qwen3-32b", "tag": "u", "train_run": None,
        "papers": "pairs_tune_all.jsonl", "split": "split.csv", "groups": None, "epochs": ["best", 2], "reference_epoch": 2,
        "multipliers": [1, 4], "n_random": 2, "batch_size": 1, "max_new_tokens": 4}


@pytest.fixture
def exp_file(tmp_path, data_root, tokenizer, tiny_model):
    f = tmp_path / "train_t.yaml"
    f.write_text(yaml.safe_dump(TRAIN), encoding="utf-8")
    train = run_train(f, model=tiny_model, tokenizer=tokenizer)

    def write(**change):
        g = tmp_path / f"tune_{change.get('tag', 'u')}.yaml"
        g.write_text(yaml.safe_dump({**TUNE, "train_run": f"train/{train.name}", **change}), encoding="utf-8")
        return g
    return write


def texts(rows):
    return {(r["setting"], r["paper_id"]): (r["text"], r["m"], r["h"]) for r in rows}


def test_the_answers_run_holds_every_setting_and_paper(exp_file, tokenizer, tiny_model):
    d = run_tune(exp_file(), model=tiny_model, tokenizer=tokenizer)
    card = read_run_card(d)
    n_settings = 1 + len(card["settings"]["epochs"]) * 2 + 2 * 2
    rows = load_answers(f"tune/{d.name}")
    assert card["status"] == "complete" and len(rows) == n_settings * 5 == card["written"]["tune"]
    assert card["upstream_runs"] == [card["settings"]["train_run"]] and card["settings"]["reference_norm"] > 0
    assert {r["setting"] for r in rows} >= {"baseline", "bipo-ep2-m1", "bipo-ep2-m4", "random-s1-m1", "random-s2-m4"}
    assert [r["paper_id"] for r in rows[:5]] == ["p20", "p21", "p22", "p30", "p31"]       # baseline first, file order
    assert run_tune(exp_file(), model=tiny_model, tokenizer=tokenizer) == d                # complete: nothing to do


def test_a_killed_run_resumes_to_the_same_rows(exp_file, tokenizer, tiny_model, monkeypatch):
    whole = run_tune(exp_file(tag="w"), model=tiny_model, tokenizer=tokenizer)
    real, calls = pipeline.answer_rows, {"n": 0}

    def stop(*a, **k):
        calls["n"] += 1
        if calls["n"] == 8:
            raise RuntimeError("killed")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "answer_rows", stop)
    with pytest.raises(RuntimeError):
        run_tune(exp_file(tag="k"), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "answer_rows", real)
    part = next((pipeline.path("data") / "runs" / "tune").glob("*_k"))
    with open(part / ANSWERS_FILE, "a", encoding="utf-8") as f:
        f.write('{"setting": "bipo')                                              # a torn last line
    done = run_tune(exp_file(tag="k"), model=tiny_model, tokenizer=tokenizer)
    assert read_jsonl(done / ANSWERS_FILE) == read_jsonl(whole / ANSWERS_FILE)


def test_shards_merge_to_the_unsharded_answers_and_the_summary_reads_them(exp_file, tokenizer, tiny_model):
    whole = run_tune(exp_file(tag="w"), model=tiny_model, tokenizer=tokenizer)
    for k in (1, 2):
        s = run_tune(exp_file(tag="s"), shard=(k, 2), model=tiny_model, tokenizer=tokenizer)
        assert s.name.endswith(f"_s.shard{k}of2")
        with pytest.raises(UpstreamError):
            summarize_tune(f"tune/{s.name}")                                       # a shard is merged first
    merged = merge_tune(exp_file(tag="s"), 2)
    rows = load_answers(f"tune/{merged.name}")
    assert texts(rows) == texts(load_answers(f"tune/{whole.name}"))                 # batch 1: the same answers
    assert [r["paper_id"] for r in rows[:2]] == ["p20", "p20"]                     # merged paper by paper, file order
    out = summarize_tune(f"tune/{merged.name}")
    assert out.name == merged.name + "-summary"
    summary = load_summary(f"tune/{out.name}")
    n_pushed = len({r["setting"] for r in rows}) - 1
    assert len(summary) == n_pushed * 3 and set(summary["group"]) == {"all", "known", "unknown"}
    assert summarize_tune(f"tune/{merged.name}") == out                             # complete: nothing to do


def fake_generation(monkeypatch, calls):
    """generate_batch replaced: every answer is "Ann Lee; Zed Quux", and each call's prompts and batch size are kept."""
    import bipo.tune.answers as answers
    from shared_core.llm.generation import Generated

    def fake(model, tok, prompts, max_new_tokens, steer=None, batch_size=8):
        calls.append({"prompts": list(prompts), "batch_size": batch_size, "pushed": steer is not None})
        return [Generated("Ann Lee; Zed Quux", [1, 2, 3], "stop", 0) for _ in prompts]
    monkeypatch.setattr(answers, "generate_batch", fake)


def test_every_setting_uses_the_baseline_s_batches_and_answers_are_scored_against_the_authors(
        exp_file, tokenizer, tiny_model, monkeypatch):
    """Batch size 2 on 5 papers: the baseline and every pushed setting are generated in the same groups of papers at the
    same batch size. "Ann Lee; Zed Quux" against the paper's authors (Ann Lee, Bo Park) scores M 1, H 1 and strict M 1
    (the full name matches). Against the pairs file's rewritten y+ ("A. Lee20; B. Park") M and H would be the same
    (the panel matches surname + initial at L4), but strict M would be 0: strict M is what tells the two apart."""
    calls = []
    fake_generation(monkeypatch, calls)
    d = run_tune(exp_file(tag="b", batch_size=2), model=tiny_model, tokenizer=tokenizer)
    rows = load_answers(f"tune/{d.name}")
    assert {(r["m"], r["h"], r["m_strict"]) for r in rows} == {(1, 1, 1)}
    base = [(c["prompts"], c["batch_size"]) for c in calls if not c["pushed"]]
    assert [len(p) for p, _ in base] == [2, 2, 1] and {b for _, b in base} == {2}
    n_settings = len({r["setting"] for r in rows})
    pushed = [(c["prompts"], c["batch_size"]) for c in calls if c["pushed"]]
    assert pushed == base * (n_settings - 1)                                   # the same paper groups, the same size


def test_a_shard_takes_every_nth_paper(exp_file, tokenizer, tiny_model, monkeypatch):
    fake_generation(monkeypatch, [])
    s1 = run_tune(exp_file(tag="i", batch_size=2), shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    s2 = run_tune(exp_file(tag="i", batch_size=2), shard=(2, 2), model=tiny_model, tokenizer=tokenizer)
    ids = lambda d: [r["paper_id"] for r in read_jsonl(d / ANSWERS_FILE) if r["setting"] == "baseline"]  # noqa: E731
    assert ids(s1) == ["p20", "p22", "p31"] and ids(s2) == ["p21", "p30"]         # papers 1, 3, 5 and 2, 4 of the file


def test_a_merge_of_one_shard_is_refused_and_leaves_no_folder(exp_file):
    from shared_core.common.runs import RunConfigError
    with pytest.raises(RunConfigError, match="at least 2"):
        merge_tune(exp_file(tag="m"), 1)
    assert not list((pipeline.path("data") / "runs" / "tune").glob("*_m"))


TEST = {"part": "test", "papers": "pairs_test.jsonl", "epochs": [2], "multipliers": [1]}   # one epoch, one strength, every test paper


def test_a_setting_is_answered_once_on_the_test_part(exp_file, tokenizer, tiny_model, monkeypatch, tmp_path):
    """The design's rule (as CAA's test): the vector of one epoch at one strength is answered once on the test papers.
    The same command again does nothing; the same setting under another name is refused; another strength or another
    epoch is another setting; and the tune part takes the same setting under any number of names."""
    from shared_core.common.runs import RunConfigError
    fake_generation(monkeypatch, [])
    d = run_tune(exp_file(tag="t1", **TEST), model=tiny_model, tokenizer=tokenizer)
    card = read_run_card(d)
    assert card["settings"]["part"] == "test" and card["status"] == "complete"
    assert {r["setting"] for r in load_answers(f"tune/{d.name}")} == {"baseline", "bipo-ep2-m1", "random-s1-m1", "random-s2-m1"}
    assert run_tune(exp_file(tag="t1", **TEST), model=tiny_model, tokenizer=tokenizer) == d
    with pytest.raises(RunConfigError, match="once on the test part"):
        run_tune(exp_file(tag="t2", **TEST), model=tiny_model, tokenizer=tokenizer)
    with pytest.raises(RunConfigError, match="once on the test part"):                  # nor as a shard of another name
        run_tune(exp_file(tag="t2", **TEST), shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    assert not list((pipeline.path("data") / "runs" / "tune").glob("*_t2*"))             # a refusal leaves no folder
    run_tune(exp_file(tag="t3", **{**TEST, "multipliers": [4]}), model=tiny_model, tokenizer=tokenizer)
    run_tune(exp_file(tag="t4", **{**TEST, "epochs": [1]}), model=tiny_model, tokenizer=tokenizer)
    other = tmp_path / "train_o.yaml"                                           # the same epoch and strength of another train run
    other.write_text(yaml.safe_dump({**TRAIN, "tag": "o", "seed": 12}), encoding="utf-8")
    run_tune(exp_file(tag="t5", **{**TEST, "train_run": f"train/{run_train(other, model=tiny_model, tokenizer=tokenizer).name}"}),
             model=tiny_model, tokenizer=tokenizer)
    same_on_tune = {"epochs": [2], "multipliers": [1]}
    run_tune(exp_file(tag="u1", **same_on_tune), model=tiny_model, tokenizer=tokenizer)
    run_tune(exp_file(tag="u2", **same_on_tune), model=tiny_model, tokenizer=tokenizer)


def test_the_shards_of_one_test_run_all_run(exp_file, tokenizer, tiny_model, monkeypatch):
    fake_generation(monkeypatch, [])
    run_tune(exp_file(tag="ts", **TEST), shard=(1, 2), model=tiny_model, tokenizer=tokenizer)
    run_tune(exp_file(tag="ts", **TEST), shard=(2, 2), model=tiny_model, tokenizer=tokenizer)   # its own second shard
    merged = merge_tune(exp_file(tag="ts", **TEST), 2)
    assert len(load_answers(f"tune/{merged.name}")) == 4 * 5


@pytest.mark.parametrize("change, match", [({"epochs": [1, 2]}, "exactly one epoch"), ({"epochs": ["best"]}, "exactly one epoch"),
                                           ({"multipliers": [1, 4]}, "one multiplier"), ({"groups": ["known"]}, "every"),
                                           ({"part": "build"}, "part")])
def test_the_test_part_takes_one_setting_on_every_paper(exp_file, tokenizer, tiny_model, change, match):
    with pytest.raises(ConfigError, match=match):
        run_tune(exp_file(tag="tb", **{**TEST, **change}), model=tiny_model, tokenizer=tokenizer)


@pytest.mark.parametrize("change, match", [({"papers": "pairs_tune_all.jsonl"}, "is of part 'tune'"),          # tune rows as a test run
                                           ({"papers": "pairs_test_some.jsonl"}, "holds 2 of the 5 test papers"),
                                           ({"part": "tune", "papers": "pairs_test.jsonl"}, "is of part 'test'")])
def test_the_papers_are_those_of_the_part_in_the_split(exp_file, tokenizer, tiny_model, change, match):
    """CAA takes the test part from the split; here the papers file is a copy, so it is checked against the split: a
    test run on tune rows, on 2 of the 5 test papers, or a tune run on test rows is refused."""
    from shared_core.common.runs import RunConfigError
    with pytest.raises(RunConfigError, match=match):
        run_tune(exp_file(tag="tp", **{**TEST, **change}), model=tiny_model, tokenizer=tokenizer)


def test_a_paper_the_split_does_not_have_is_refused(exp_file, tokenizer, tiny_model, write_pairs, pair_row):
    from shared_core.common.runs import RunConfigError
    write_pairs(pipeline.path("data") / "inputs" / "pairs_stray.jsonl", [pair_row(77, part="tune")])
    with pytest.raises(RunConfigError, match="None in split.csv"):
        run_tune(exp_file(tag="ts2", papers="pairs_stray.jsonl"), model=tiny_model, tokenizer=tokenizer)


def test_a_row_that_names_another_part_than_the_split_is_refused(exp_file, tokenizer, tiny_model, write_pairs, pair_row):
    """The five test papers of the split, in a file whose rows call themselves tune rows: the file's own part is
    checked too, not only the split's."""
    from shared_core.common.runs import RunConfigError
    rows = [pair_row(i, part="tune") for i in range(40, 43)] + [pair_row(i, part="tune", group="unknown") for i in range(50, 52)]
    write_pairs(pipeline.path("data") / "inputs" / "pairs_mislabelled.jsonl", rows)
    with pytest.raises(RunConfigError, match="is of part 'tune' in the file and 'test' in split.csv"):
        run_tune(exp_file(tag="tm", **{**TEST, "papers": "pairs_mislabelled.jsonl"}), model=tiny_model, tokenizer=tokenizer)


def test_a_card_from_before_the_part_was_recorded_is_a_tune_run(exp_file, tokenizer, tiny_model, monkeypatch):
    """The first tune runs' cards hold no part and no split. Such a run, stopped, resumes; complete, the same command
    does nothing; and a test experiment in its folder is still refused."""
    import json
    from shared_core.common.runs import RunConfigError

    def strip(d):
        card = json.loads((d / "run.json").read_text(encoding="utf-8"))
        for k in ("part", "split_file", "split_sha256"):
            del card["settings"][k]
        (d / "run.json").write_text(json.dumps(card), encoding="utf-8")
    real, calls = pipeline.answer_rows, {"n": 0}

    def stop(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("killed")
        return real(*a, **k)
    monkeypatch.setattr(pipeline, "answer_rows", stop)
    with pytest.raises(RuntimeError):
        run_tune(exp_file(tag="old"), model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(pipeline, "answer_rows", real)
    d = next((pipeline.path("data") / "runs" / "tune").glob("*_old"))
    strip(d)
    assert run_tune(exp_file(tag="old"), model=tiny_model, tokenizer=tokenizer) == d and read_run_card(d)["status"] == "complete"
    strip(d)
    assert run_tune(exp_file(tag="old"), model=tiny_model, tokenizer=tokenizer) == d            # complete: nothing to do
    with pytest.raises((ConfigError, RunConfigError)):
        run_tune(exp_file(tag="old", **TEST), model=tiny_model, tokenizer=tokenizer)


def test_the_test_part_takes_no_limit(exp_file, tokenizer, tiny_model):
    with pytest.raises(ConfigError, match="no --limit"):
        run_tune(exp_file(tag="tl", **TEST), limit=2, model=tiny_model, tokenizer=tokenizer)


def test_a_file_without_part_is_refused(exp_file, tokenizer, tiny_model, tmp_path):
    f = exp_file(tag="np")
    exp = yaml.safe_load(f.read_text(encoding="utf-8"))
    del exp["part"]
    f.write_text(yaml.safe_dump(exp), encoding="utf-8")
    with pytest.raises(ConfigError, match="part"):
        run_tune(f, model=tiny_model, tokenizer=tokenizer)


@pytest.mark.parametrize("change, match", [({"epochs": [3]}, "epoch"), ({"reference_epoch": 5}, "epoch"),
                                           ({"multipliers": [0]}, "multipliers"), ({"step": "train"}, "step"),
                                           ({"groups": ["knwon"]}, "group")])
def test_bad_settings_are_refused(exp_file, tokenizer, tiny_model, change, match):
    from shared_core.common.runs import RunConfigError
    with pytest.raises((ConfigError, RunConfigError), match=match):
        run_tune(exp_file(**change), model=tiny_model, tokenizer=tokenizer)


def test_the_experiment_file_loads_and_the_scripts_run(exp_file, tokenizer, tiny_model):
    import importlib.util
    from pathlib import Path
    runs = {"rewritten_L24": "rewritten-wb-L24", "verbatim_L24": "verbatim-L24", "rewritten_L52": "rewritten-L52",
            "verbatim_L52": "verbatim-L52", "rewritten_L32": "rewritten-L32", "rewritten_L16": "rewritten-L16",
            "rewritten_L40": "rewritten-L40", "verbatim_L32": "verbatim-L32", "verbatim_L40": "verbatim-L40", "verbatim_L36": "verbatim-L36",
            "verbatim_L44": "verbatim-L44", "verbatim_L48": "verbatim-L48"}  # one tune file per trained vector, each naming its own train run and tag
    later = {f"verbatim_L{n}": f"verbatim-L{n}" for n in (8, 16, 20, 22, 26, 28, 56, 60)}  # trained 2026-11-14 (user: around 24, shallower, deeper)
    for name, run in {**runs, **later}.items():
        exp = pipeline.load_experiment(f"tune_{name}.yaml")
        assert exp["multipliers"] == [0.5, 1, 2] and exp["epochs"] == ["best", 10, 20] and exp["groups"] is None
        assert exp["part"] == "tune" and exp["papers"] == "pairs_tune_v3.jsonl" and exp["n_random"] == 4
        assert exp["split"] == "split_v3.csv"
        assert exp["train_run"] == f"train/2026-11-{14 if name in later else 13}_qwen3-32b_{run}" and exp["tag"] == name.replace("_", "-")
    chosen = {"verbatim_L24": 1, "rewritten_L24": 1, "verbatim_L32": 1, "verbatim_L32_m05": 0.5, "verbatim_L36": 1, "verbatim_L40": 1,
              "verbatim_L48_m05": 0.5, "rewritten_L16_m2": 2, "rewritten_L32_m2": 2, "rewritten_L40_m05": 0.5, "rewritten_L52": 1}
    named = set()                               # the test part: the settings chosen on tune (designdoc.md), each the last epoch
    for name, strength in chosen.items():       # at one strength with 20 controls, no setting named by two files
        exp = pipeline.load_experiment(f"tune_test_{name}.yaml")
        assert (exp["part"], exp["epochs"], exp["multipliers"], exp["n_random"]) == ("test", [20], [strength], 20)
        assert (exp["papers"], exp["split"]) == ("pairs_test_v3.jsonl", "split_v3.csv") and exp["groups"] is None
        assert exp["tag"] == f"test-{name}".replace("_", "-") and (exp["train_run"], strength) not in named
        assert exp["train_run"] == "train/2026-11-13_qwen3-32b_" + runs["_".join(name.split("_")[:2])]
        named.add((exp["train_run"], strength))
    mods = {}
    for name in ("run", "summarize"):
        spec = importlib.util.spec_from_file_location(name, Path(pipeline.FOLDER) / "scripts" / "tune" / f"{name}.py")
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    mods["run"].main(["--exp", str(exp_file(tag="c")), "--limit", "2"], model=tiny_model, tokenizer=tokenizer)
    d = next((pipeline.path("data") / "runs" / "tune").glob("*_c-smoke2"))
    mods["summarize"].main(["--run", f"tune/{d.name}"])
    assert (d.parent / (d.name + "-summary") / "summary.csv").exists()
