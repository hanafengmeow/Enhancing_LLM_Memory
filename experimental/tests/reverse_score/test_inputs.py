"""reverse_score's inputs, checked on the real copied files: the pairs join their forward scores one to one, and a
changed pairs file or a missing score is refused."""

import pytest
import yaml

from experimental.reverse_score import inputs
from shared_core.common.runs import RunConfigError

pytestmark = pytest.mark.real_data


@pytest.fixture
def cfg():
    file = inputs.inputs_dir().parents[1] / "config" / "reverse_score.yaml"
    return yaml.safe_load(file.read_text(encoding="utf-8"))


def test_every_scored_pair_joins_its_forward_scores(cfg):
    rows = inputs.load_pairs(cfg)
    assert len(rows) == 560 and len({r["paper_id"] for r in rows}) == 560       # BiPO's n_eval_pairs of this version
    assert all(r["gold"].strip() and r["greedy"].strip() and r["gold"] != r["greedy"] for r in rows)
    first = rows[0]                                                               # the first known tune paper, by hand
    assert first["paper_id"] == "81bad11ef3d7debb1c6047c61f31171c785ae56c" and first["gold"] == "A. Jahromi; K. Rahmanian"
    assert first["forward_gold"] == pytest.approx(-57.28053283691406) and first["forward_greedy"] == pytest.approx(-43.341217041015625)
    assert first["n_gold_names"] == 2 and first["n_greedy_names"] == 10 and first["cut_off"] is True
    assert first["part"] == "tune" and first["n_tokens_gold"] == 10 and first["n_tokens_greedy"] == 69


def test_the_title_pool_is_the_build_and_tune_papers(cfg):
    pool = inputs.title_pool(cfg)
    assert len(pool) == 5279 and all(p["title"] for p in pool)
    assert {p["part"] for p in pool} == {"build", "tune"} and not any("authors" in p or "y_plus" in p for p in pool)
    assert {r["paper_id"] for r in inputs.load_pairs(cfg)} <= {p["paper_id"] for p in pool}


def test_another_pairs_file_is_refused(cfg):
    with pytest.raises(RunConfigError, match="sha256"):
        inputs.load_pairs({**cfg, "pairs_sha256": "0" * 64})


def test_a_pair_without_its_forward_score_is_refused(cfg, tmp_path, monkeypatch):
    forward = inputs.inputs_dir() / cfg["forward"]
    short = tmp_path / "forward.jsonl"
    short.write_text("".join(forward.read_text(encoding="utf-8").splitlines(keepends=True)[1:]), encoding="utf-8")
    with pytest.raises(RunConfigError, match="do not match"):
        inputs.load_pairs({**cfg, "forward": str(short)})
