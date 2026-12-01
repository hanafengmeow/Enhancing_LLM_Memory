"""What the lists tests share: a judge run on the ``answered`` fixture's candidates (a fake judge, no network) and the
experiment file a test writes."""

import json

import pytest

from fakes import JUDGE, answer, sync

LISTS = dict(description="test", step="lists", model="qwen3-32b", tag="l", answer_tag="t", shards=2, papers=["papers_tune.jsonl"],
             judge_tag="j", keep=["names", "names_plus_text"], exclude_flags=[], workers=1)


@pytest.fixture
def lists_exp(tmp_path):
    def write(name="lists_l.yaml", drop=(), **change):
        f = tmp_path / "exp" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: v for k, v in {**LISTS, **change}.items() if k not in drop}), encoding="utf-8")
        return f
    return write


@pytest.fixture
def judged(copy_root, tmp_path, monkeypatch):
    """``judge(labels_of=None, names_of=None, **change)``: a complete judge run on the copied data root. ``labels_of``
    and ``names_of``: {first candidate text of a paper: its labels / {candidate: names read}}; any other paper's
    candidates are names, an empty text no_names. Returns the run folder."""
    from starts_choice.judge.pipeline import run_judge

    def judge(labels_of=None, names_of=None, **change):
        def reply(texts):
            labels = (labels_of or {}).get(texts[0]) or ["no_names" if not t.strip() else "names" for t in texts]
            return answer(labels, (names_of or {}).get(texts[0]))
        sync(monkeypatch, reply)
        f = tmp_path / "exp" / f"judge_{change.get('tag', 'j')}.yaml"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({**JUDGE, **change}), encoding="utf-8")
        return run_judge(f)
    return judge
