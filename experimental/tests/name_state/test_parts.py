"""name_state's pieces on hand-made cases: the segments of an answer, the label of each name, the folds, the AUC and
the probe."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experimental.name_state import probe                                             # noqa: E402
from experimental.name_state.labels import MADE_UP, REPEAT, TRUE, UNALIGNED, author_index, label_answer     # noqa: E402
from experimental.name_state.spans import segments, token_span                         # noqa: E402


def test_segments_and_their_tokens():
    text = "A. Adams; Xavier Xu;  Brown ;"
    segs = segments(text)
    assert [s["text"] for s in segs] == ["A. Adams", "Xavier Xu", "Brown"]
    assert all(text[s["char_start"]:s["char_end"]] == s["text"] for s in segs)
    offsets = [(i, i + 1) for i in range(len(text))]                               # one token per character
    assert token_span(offsets, segs[1]["char_start"], segs[1]["char_end"]) == (10, 18)
    merged = [(0, 2), (2, 9), (9, 17), (17, 19), (19, 29)]                           # tokens that hold a space or a semicolon too
    assert token_span(merged, segs[0]["char_start"], segs[0]["char_end"]) == (0, 1)
    assert token_span(merged, segs[1]["char_start"], segs[1]["char_end"]) == (2, 3)
    with pytest.raises(ValueError):
        token_span([(0, 3)], 5, 8)


PAPERS = {"p1": {"paper_id": "p1", "field": "medicine", "authors": ["Ann B. Adams", "Carl Diaz"]},
          "p2": {"paper_id": "p2", "field": "medicine", "authors": ["Xavier Xu"]},
          "p3": {"paper_id": "p3", "field": "physics", "authors": ["Olga Petrova"]}}


def test_labels_true_made_up_repeat_and_elsewhere():
    index = author_index(PAPERS)
    segs = ["Ann Adams", "Xavier Xu", "Olga Petrova", "Quentin Zzyzx", "Ann Adams"]
    labels = label_answer(PAPERS["p1"], "; ".join(segs), None, segs, index)
    assert [l["kind"] for l in labels] == [TRUE, MADE_UP, MADE_UP, MADE_UP, REPEAT]
    assert 1 <= labels[0]["level"] <= 4
    assert [labels[i]["elsewhere"] for i in (1, 2, 3)] == [True, True, False]        # authors of p2 and p3; nobody's
    assert [labels[i]["elsewhere_same_field"] for i in (1, 2, 3)] == [True, False, False]
    own = label_answer(PAPERS["p2"], "Xavier Xu; Carl Diaz", None, ["Xavier Xu", "Carl Diaz"], index)
    assert [l["kind"] for l in own] == [TRUE, MADE_UP] and own[1]["elsewhere"] is True


def test_an_answer_the_panel_reads_otherwise_is_unaligned():
    index = author_index(PAPERS)
    text = "I do not know the authors of this paper."
    labels = label_answer(PAPERS["p1"], text, None, [text], index)
    assert [l["kind"] for l in labels] == [UNALIGNED]


def test_folds_keep_a_group_together_and_auc():
    groups = ["a", "a", "b", "c", "c", "c", "d", "e"]
    folds = probe.group_folds(groups, 3, seed=1)
    assert all(len({f for g2, f in zip(groups, folds) if g2 == g}) == 1 for g in set(groups)) and set(folds) == {0, 1, 2}
    assert probe.auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert probe.auc([0.5, 0.5], [True, False]) == 0.5 and np.isnan(probe.auc([1.0, 2.0], [True, True]))


def test_the_probe_finds_a_planted_direction_and_not_shuffled_labels():
    rng = np.random.default_rng(0)
    n, d = 400, 16
    y = rng.integers(0, 2, n).astype(bool)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 3] += 2.0 * y
    groups = np.repeat(np.arange(n // 4), 4)
    folds = probe.group_folds(groups, 5, seed=0)
    shuffled = probe.shuffled_within(y, groups, np.random.default_rng(1))
    assert sorted(shuffled.tolist()) == sorted(y.tolist())
    real, null = probe.out_of_fold_scores(torch.as_tensor(X), [y, shuffled], folds, l2=1.0, iters=50)
    assert probe.auc(real, y) > 0.85 and abs(probe.auc(null, shuffled) - 0.5) < 0.12
    low, high = probe.bootstrap_auc(real, y, groups, n_boot=50, seed=0)
    assert low <= probe.auc(real, y) <= high
