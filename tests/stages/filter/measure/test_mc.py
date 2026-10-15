"""The multiple-choice part of the measure path (elm.stages.filter.measure.mc) on the tiny random model:
NaN letter probabilities stop the run before a row is written, a low letter mass stops it after the first
orders (and the next segment before loading), a next segment with another letter-mass check is refused, and
the final mass warning stays when only later orders are low. The team items are hand-built for the papers
(see ../conftest.py)."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.papers import load_candidate_papers  # noqa: E402
from elm.common import runs  # noqa: E402
from elm.common.config import prepared_dir  # noqa: E402
from elm.common.files import read_jsonl  # noqa: E402
from elm.llm.scoring import LetterReadout, NonFiniteProbabilityError  # noqa: E402
from elm.stages.filter.measure import mc  # noqa: E402
from elm.stages.filter.measure import run as measure  # noqa: E402
from elm.stages.filter.results import MC_FILE  # noqa: E402
from elm.stages.prepare.results import KIND_TEAM  # noqa: E402

N = 3

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


@pytest.fixture()
def items(serve_team_items):
    """The team items of the N papers of --limit N, served instead of data/prepared/mc_team.jsonl."""
    return serve_team_items(load_candidate_papers(N))


def run(tiny_model, tokenizer, out_dir, **kw):
    args = dict(run_dir=out_dir, limit=N, batch_size=2, mc_batch_size=5, noise_rerun=2, noise_batch_size=1, max_new_tokens=6)
    return measure.run_measure(tiny_model, tokenizer, "tiny/random", **{**args, **kw})


class NanModel:
    """Logits of NaN for every row (broken weights or an overflow): the letters must not be scored."""

    def __init__(self, vocab):
        self.vocab, self.device = vocab, torch.device("cpu")

    def __call__(self, input_ids, **kw):
        from types import SimpleNamespace
        return SimpleNamespace(logits=torch.full((input_ids.shape[0], 1, self.vocab), float("nan")))


def test_nan_letter_probabilities_stop_the_run_and_write_no_row(tokenizer, tmp_dir, items):
    papers = load_candidate_papers(N)
    with pytest.raises(NonFiniteProbabilityError, match="not finite"):
        mc.ask_mc(NanModel(len(tokenizer)), tokenizer, tmp_dir / MC_FILE, papers, KIND_TEAM, items, 4, 4,
                  letter_mass_min=0.0, mass_check_orders=256, top_tokens=5)
    assert (tmp_dir / MC_FILE).read_text(encoding="utf-8") == ""                     # max() never picked "A"


def test_a_low_letter_mass_stops_the_run_after_the_first_orders(tiny_model, tokenizer, tmp_dir, items):
    with pytest.raises(mc.LowLetterMassError, match="first 4 orders is 0.000.*Most probable next token") as e:
        run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, mc_batch_size=2, letter_mass_min=0.5, mass_check_orders=4)
    assert "letter_mass_min = 0.5" in str(e.value)
    assert len(read_jsonl(tmp_dir / MC_FILE)) == 4                                   # stopped after 2 batches of 2; rows kept
    with pytest.raises(mc.LowLetterMassError):                                  # the next segment stops before loading
        measure.plan_measure("tiny/random", run_dir=tmp_dir, limit=N, batch_size=2, mc_batch_size=2, noise_rerun=0,
                             noise_batch_size=1, max_new_tokens=6, letter_mass_min=0.5, mass_check_orders=4)
    # a kind smaller than base.yaml's mass_check_orders (256) is checked once all of its orders are written
    with pytest.raises(mc.LowLetterMassError, match=f"first {N * 4} orders"):
        run(tiny_model, tokenizer, tmp_dir / "small", noise_rerun=0, letter_mass_min=0.5)


def test_a_later_segment_with_another_letter_mass_check_is_refused(tiny_model, tokenizer, tmp_dir, items):
    """The threshold and the number of orders checked decide when the run stops, so they are settings of the
    run (audit CFG-I5): the next segment of a chain with other values is refused before the model is loaded."""
    plan = lambda **kw: measure.plan_measure("tiny/random", run_dir=tmp_dir, limit=N, batch_size=2,   # noqa: E731
                                             mc_batch_size=2, noise_rerun=0, max_new_tokens=6, **kw)
    run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, mc_batch_size=2, letter_mass_min=0.0, mass_check_orders=4)
    settings = runs.read_run_card(tmp_dir)["settings"]
    assert (settings["letter_mass_min"], settings["mass_check_orders"], settings["mc_top_tokens"]) == (0.0, 4, 5)
    plan(letter_mass_min=0.0, mass_check_orders=4)                                    # the same values: fine
    for kw, key in (({"letter_mass_min": 0.4, "mass_check_orders": 4}, "letter_mass_min"),
                    ({"letter_mass_min": 0.0}, "mass_check_orders"),                  # base.yaml's 256, not the run's 4
                    ({"letter_mass_min": 0.0, "mass_check_orders": 4, "top_tokens": 3}, "mc_top_tokens")):
        with pytest.raises(runs.RunConfigError, match=f"{key}: this folder has"):
            plan(**kw)


def test_the_final_mass_warning_stays_when_only_later_orders_are_low(tiny_model, tokenizer, tmp_dir, items, monkeypatch,
                                                                      capsys):
    real, calls = mc.letter_readout_batch, []

    def first_batch_answers(*a, **kw):                                               # the first batch: mass 1
        out = real(*a, **kw)
        calls.append(1)
        if len(calls) == 1:
            out = [LetterReadout({"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}, "A", 1.0, r.token_probs, r.top_tokens) for r in out]
        return out

    monkeypatch.setattr(mc, "letter_readout_batch", first_batch_answers)
    run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, mc_batch_size=4, letter_mass_min=0.4,
        mass_check_orders=4)                                                                    # first 4: mean 1, passes
    assert "WARNING: the letter mass is below 0.4" in capsys.readouterr().out                    # all 12: mean about 1/3
