"""Fixtures of the recognize tests: a hand-made upstream chain (answer -> judge -> merge) under the exact run references
of the pools table (design section 8), written in the test's data root, so the step binds its pool as it will on the
cluster; and a model stand-in that fails on first use, to show that a refusal comes before the model is touched."""

import json

import pytest

from shared_core.common.runs import COMPLETE, write_run_card

from popqa.common.normal import normal_form

POOLS = {8: "merge/2026-12-14_qwen3-32b_starts-first8", 16: "merge/2026-12-14_qwen3-32b_starts-first16",
         32: "merge/2026-12-09_qwen3-32b_starts-all2"}
ANSWER = "answer/2026-12-09_qwen3-32b_starts-all"
JUDGE = "judge/2026-12-09_qwen3-32b_starts-all-subagent2"


def merge_row(text_id: str, texts: list[str], numbers: list[int] | None = None) -> dict:
    """One merge row as merge writes it; ``numbers``: the option numbers (default 0, 1, ...)."""
    numbers = list(range(len(texts))) if numbers is None else numbers
    return {"text_id": text_id, "n_candidates": 8, "n_unsure": 0, "n_non_english": 0,
            "options": [{"option": i, "text": t, "normal": normal_form(t), "candidates": [i], "spellings": [[t, 1]]}
                        for i, t in zip(numbers, texts)]}


@pytest.fixture
def write_chain(inputs, data_root):
    """``write(k, rows, model=..., status=..., manifest=..., n_candidates=..., first_candidates=...)``: the answer, judge
    and merge run cards of the pool of K ``k`` (the merge run under POOLS[k]) and the merge run's ``rows``
    (``merge_row`` dicts). ``first_candidates`` None leaves the key out of the merge card, as the 32-start run has it."""
    runs = data_root / "data" / "runs"
    real_manifest = (inputs / "data" / "inputs" / "manifest.csv").read_text(encoding="utf-8")

    def write(k, rows, model="qwen3-32b", status=COMPLETE, manifest=None, n_candidates=32, first_candidates="k"):
        answer, judge, merge = runs / ANSWER, runs / JUDGE, runs / POOLS[k]
        for d in (answer, judge, merge):
            d.mkdir(parents=True, exist_ok=True)
        write_run_card(answer, status=COMPLETE, upstream_runs=[],
                       settings={"model": model, "inputs_manifest": manifest or real_manifest,
                                 "n_candidates": n_candidates, "limit": None, "shard": None})
        write_run_card(judge, status=COMPLETE, upstream_runs=[ANSWER],
                       settings={"model": model, "source_step": "answer", "source_tag": "starts-all", "source_shards": 1})
        fc = k if first_candidates == "k" else first_candidates
        write_run_card(merge, status=status, upstream_runs=[JUDGE],
                       settings={"model": model, "judge_tag": "starts-all-subagent2",
                                 **({} if fc is None else {"first_candidates": fc})})
        (merge / "options.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return merge
    return write


class Untouchable:
    """A model that must not be used: any attribute read fails."""

    def __getattr__(self, name):
        raise AssertionError(f"the model was used ({name}) before the refusal")
