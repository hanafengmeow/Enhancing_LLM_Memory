"""Several experiment files in one process (pipeline.run_choose_many and scripts/choose/run.py with --exp given
several times), on the tiny Step 2 run of test_pipeline.py: two files give two complete runs, in the order given, with
the model loaded once, and a second call loads nothing and rewrites nothing; the refusals before any folder is made
(two files of one tag, the same file twice, no file, --tag with two files); and the command passes EVERY --exp on (a
command that kept only the first would exit 0 after one run, and the job's chain would end as finished)."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from gen_select.choose import pipeline  # noqa: E402
from shared_core.common.config import ConfigError, runs_dir  # noqa: E402
from shared_core.common.files import sha256_file  # noqa: E402
from shared_core.common.runs import read_run_card  # noqa: E402

ANSWERS = [["I do not know."] * 3, ["A. One; B. Two"] * 3, ["A. One", "C. Three", "D. Four; E. Five"]]
ROWS = {"lists": 3, "names": 2 + 3}     # paper 2's three lists in 3 orders; papers 1 and 2's two and four people
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "choose" / "run.py"


def test_several_experiment_files_run_one_after_another_with_the_model_loaded_once(make_group_run, monkeypatch,
                                                                                   tiny_model, tokenizer, choose_exp):
    from gen_select.common import answer_run
    group_run, _ = make_group_run("ch-many", ANSWERS)
    loads = []
    monkeypatch.setattr(answer_run, "load_model", lambda hf_id: loads.append(hf_id) or (tiny_model, tokenizer))
    exps = [choose_exp(group_run, "lists", tag="ch-many-lists"), choose_exp(group_run, "names", tag="ch-many-names")]
    runs = pipeline.run_choose_many(exps)
    assert [r.name.split("_")[-1] for r in runs] == ["ch-many-lists", "ch-many-names"]          # the order given
    assert len(loads) == 1                                              # the second run got the first run's model
    for run, question in zip(runs, ("lists", "names")):
        card = read_run_card(run)
        assert card["status"] == "complete" and card["written"] == {"choose": ROWS[question]}
        assert card["settings"]["question"] == question
    before = [sha256_file(r / "choices.jsonl.gz") for r in runs]
    assert pipeline.run_choose_many(exps) == runs                       # both complete: passed over ...
    assert len(loads) == 1 and before == [sha256_file(r / "choices.jsonl.gz") for r in runs]   # ... nothing loaded


def test_several_experiment_files_must_name_one_run_each_and_take_no_tag(make_group_run, tiny_model, tokenizer,
                                                                         choose_exp):
    group_run, _ = make_group_run("ch-many-bad", ANSWERS)
    lists, names = choose_exp(group_run, "lists", tag="ch-bad"), choose_exp(group_run, "names", tag="ch-bad")
    other = choose_exp(group_run, "names", tag="ch-bad-2")              # a second run of its own, for the --tag case
    for exps, tag in (([lists, names], None), ([lists, lists], None), ([], None), ([lists, other], "one-tag")):
        with pytest.raises(ConfigError):
            pipeline.run_choose_many(exps, tag=tag, model=tiny_model, tokenizer=tokenizer)
    assert not list(runs_dir("choose").glob("*_ch-bad*")) and not list(runs_dir("choose").glob("*_one-tag"))


def test_the_command_passes_every_exp_on_in_the_order_given(monkeypatch):
    spec = importlib.util.spec_from_file_location("choose_run_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    got = []
    monkeypatch.setattr(script, "run_choose_many", lambda exps, **kw: got.append((list(exps), kw)))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--exp", "a.yaml", "--exp", "b.yaml", "--exp", "c.yaml"])
    script.main()
    assert got == [(["a.yaml", "b.yaml", "c.yaml"], {"tag": None, "accept_code_change": None})]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--exp", "a.yaml", "--tag", "t", "--accept-code-change", "why"])
    script.main()
    assert got[1] == (["a.yaml"], {"tag": "t", "accept_code_change": "why"})
