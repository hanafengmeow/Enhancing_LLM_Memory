"""Rows of token ids as one padded batch, so that every row equals its own single run, and the check of
that on the real model.

Prompts are padded on the LEFT (the last prompt token stays at index -1, as ``generate`` wants);
teacher-forced sequences on the RIGHT. Position ids come from the attention mask, so a padded row sees
exactly the positions it would see alone ("content positions": 0, 1, 2, ... over its real tokens).
The steering hook (hooks.py) keys on these positions, which is what makes a padded batch, a cached
suffix pass and a single run steer the same tokens.

On the tiny test model a batch equals the single runs exactly; bf16 kernels on a GPU are not
batch-invariant, so the speed test (scripts/cluster/bench_model.py) runs each path at several batch sizes
(``bench_batch_sizes``: each call timed with its peak GPU memory, ``timed_call``), compares every batched
result with the one-at-a-time result within the tolerances of base.yaml ``batching`` (``batching_checks``)
and picks the largest batch size that passes and fits (``largest_passing``).
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field

import torch

from ..common.config import ConfigError, check_keys, load_config

PAD_SIDES = ("left", "right")
TURN_START_TOKEN = "<|im_start|>"     # opens every turn of the Qwen chat template; the assistant's is the last one
TURN_END_TOKEN = "<|im_end|>"         # closes every turn: an answer that ends as the template asks stops at it


def token_ids(tokenizer, text: str) -> list[int]:
    """The ids of a text that already carries the chat template (no special tokens are added)."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def pad_token_id(tokenizer) -> int:
    """The pad id, read from the tokenizer (Qwen3: 151643, not the end-of-turn id 151645); the end-of-text
    id when the tokenizer has no pad token."""
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def pad_rows(rows: list[list[int]], pad_id: int, side: str = "left",
             device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(input_ids, attention_mask)`` as ``[B, T]`` long tensors, ``T`` the longest row."""
    if side not in PAD_SIDES:
        raise ValueError(f"side must be one of {PAD_SIDES}, got {side!r}")
    width = max((len(r) for r in rows), default=0)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        where = slice(width - len(r), width) if side == "left" else slice(0, len(r))
        input_ids[i, where] = torch.tensor(r, dtype=torch.long)
        mask[i, where] = 1
    return input_ids.to(device), mask.to(device)


def position_ids_of(attention_mask: torch.Tensor) -> torch.Tensor:
    """Content positions of a padded batch: 0, 1, 2, ... over the real tokens of each row, 0 at the pads
    (the same rule as ``generate``)."""
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


def last_index(row: list[int], token_id: int) -> int:
    """The last index of ``token_id`` in ``row``, -1 when absent."""
    for i in range(len(row) - 1, -1, -1):
        if row[i] == token_id:
            return i
    return -1


def assistant_starts(tokenizer, rows: list[list[int]]) -> list[int]:
    """The index of the ``<|im_start|>`` that opens the assistant turn in each row (the last one in the row;
    -1 when the row has no turn at all)."""
    tid = tokenizer.convert_tokens_to_ids(TURN_START_TOKEN)
    return [last_index(r, tid) for r in rows]


# ── batched = one at a time, within base.yaml batching (the speed test) ──────

# The three model paths a batch size is chosen for, and the base.yaml batching keys each is checked by.
LETTERS, ANSWERS, CANDIDATES = "letters", "answers", "candidates"
CHECKS = {LETTERS: ("same_letter_min", "letter_prob_max_diff"), ANSWERS: ("same_answer_min",),
          CANDIDATES: ("logp_per_token_max_diff",)}


def batching_tolerances() -> dict[str, float]:
    """base.yaml ``batching``: how far a batched result may differ from the one-at-a-time result, fixed
    before the speed test (user, 2026-10-14). Every key of ``CHECKS`` must be there and no other."""
    keys = [k for ks in CHECKS.values() for k in ks]
    section = check_keys(load_config().get("batching"), keys, "base.yaml batching")
    missing = [k for k in keys if k not in section]
    if missing:
        raise ConfigError(f"base.yaml batching lacks {missing}: the speed test has no tolerance for them")
    return {k: float(section[k]) for k in keys}


@dataclass(frozen=True)
class Check:
    """One comparison of a batched path with its one-at-a-time result: ``name`` (its base.yaml batching
    key), the measured ``value`` (a share for a ``*_min`` key, a largest difference for a ``*_max_diff``
    key), the ``threshold``, whether it ``passed``, and ``detail`` (what was counted, for the log)."""

    name: str
    value: float
    threshold: float
    passed: bool
    detail: str

    def line(self) -> str:
        """``same_letter_min 0.995 (min 0.99) PASS: the same most probable letter in 199 of 200 orders``."""
        bound = "min" if self.name.endswith("_min") else "max"
        return f"{self.name} {self.value:.4g} ({bound} {self.threshold:g}) {'PASS' if self.passed else 'FAIL'}: {self.detail}"


def _largest(values) -> float:
    """The largest value; NaN when any value is NaN (``max`` would skip it); 0.0 for none."""
    values = list(values)
    return math.nan if any(math.isnan(v) for v in values) else max(values, default=0.0)


def batching_checks(path: str, single: list, batched: list, tolerances: dict[str, float] | None = None) -> list[Check]:
    """The checks of base.yaml batching (``tolerances``, default ``batching_tolerances()``) for one model
    path: ``batched`` against ``single``, the same items in the same order run one at a time, each item as
    the path returns it:

    - ``letters`` (scoring.LetterReadout): ``same_letter_min``, the share of orders whose most probable
      letter (``chosen``) is the same, and ``letter_prob_max_diff``, the largest difference of one letter's
      probability; e.g. 199 of 200 orders with the same letter give 0.995, which passes 0.99;
    - ``answers`` (generation.Generated): ``same_answer_min``, the share of answers whose text is identical
      word for word (the noise re-run's ``changed`` rule); 45 of 50 give 0.90, which passes 0.90;
    - ``candidates`` (scoring.CandidateScore): ``logp_per_token_max_diff``, the largest difference of a
      candidate's log p divided by its number of tokens (a candidate tokenised differently counts as
      infinite); scored with and without the prompt cache it is also the cached = uncached check; a
      5-token candidate whose log p differs by 0.2 gives 0.04, which passes 0.05.

    A difference that is not a number (NaN) fails, and so does a comparison of no items; lists of different
    lengths are a caller's error (ValueError)."""
    if path not in CHECKS:
        raise ValueError(f"path must be one of {list(CHECKS)}, got {path!r}")
    if len(single) != len(batched):
        raise ValueError(f"{path}: {len(single)} one-at-a-time results against {len(batched)} batched ones")
    tol = tolerances or batching_tolerances()
    n = len(single)
    if n == 0:
        return [Check(k, math.nan, tol[k], False, "no items compared") for k in CHECKS[path]]
    pairs = list(zip(single, batched))
    if path == LETTERS:
        same = sum(a.chosen == b.chosen for a, b in pairs)
        diffs = [_largest(abs(a.probs[L] - b.probs[L]) for L in a.probs) for a, b in pairs]
        largest, limit = _largest(diffs), tol["letter_prob_max_diff"]
        above = sum(not d <= limit for d in diffs)
        return [Check("same_letter_min", same / n, tol["same_letter_min"], same / n >= tol["same_letter_min"],
                      f"the same most probable letter in {same} of {n} orders"),
                Check("letter_prob_max_diff", largest, limit, largest <= limit,
                      f"{above} of {n} orders have a letter probability that differs by more than {limit:g}")]
    if path == ANSWERS:
        same = sum(a.text == b.text for a, b in pairs)
        return [Check("same_answer_min", same / n, tol["same_answer_min"], same / n >= tol["same_answer_min"],
                      f"{same} of {n} answers identical word for word")]
    per_token, single_token = [], []
    for a, b in pairs:
        if list(a.token_ids) != list(b.token_ids):
            per_token.append(math.inf)
            continue
        k = len(a.token_logp)
        per_token.append(abs(sum(a.token_logp) - sum(b.token_logp)) / k if k else 0.0)
        single_token.append(_largest(abs(x - y) for x, y in zip(a.token_logp, b.token_logp)))
    largest, limit = _largest(per_token), tol["logp_per_token_max_diff"]
    above = sum(not d <= limit for d in per_token)
    return [Check("logp_per_token_max_diff", largest, limit, largest <= limit,
                  f"{above} of {n} candidates differ by more than {limit:g} per token; the largest difference of a "
                  f"single token is {_largest(single_token):.3g}")]


def largest_passing(results: dict[int, list[Check] | None]) -> int | None:
    """The batch size to use for one path: the largest whose call fitted in GPU memory (``None`` marks one
    that did not) and passed every check; the reference batch (one at a time) has no checks (``[]``) and
    passes whenever it fitted. None when nothing fitted."""
    ok = [b for b, checks in results.items() if checks is not None and all(c.passed for c in checks)]
    return max(ok, default=None)


@dataclass(frozen=True)
class Timed:
    """One call measured by ``timed_call``: its result (None when it did not fit), the seconds it took, the
    peak GPU memory it allocated in bytes (the weights included; None without a GPU) and whether it fitted."""

    out: object
    seconds: float
    peak_bytes: int | None
    fits: bool


def timed_call(fn) -> Timed:
    """Run ``fn()`` once and measure it: the wall time with the GPU synchronised before and after, and the
    peak GPU memory allocated during the call (the counter is reset first). A CUDA out-of-memory error is
    caught, the memory released and ``fits`` set to False, so a batch size that does not fit is reported
    instead of ending the speed test."""
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        out, fits = fn(), True
    except torch.cuda.OutOfMemoryError:
        out, fits = None, False
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if cuda else None
    if not fits:
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return Timed(out, seconds, peak, fits)


@dataclass
class PathBench:
    """One path run at every batch size by ``bench_batch_sizes``: the ``reference`` run every other run is
    checked against, ``timed`` (``{batch size: Timed}``) and ``checks`` (``{batch size: [Check]}``; ``[]`` for
    the batch-1 run when it is the reference itself; None for a run that did not fit or had no reference)."""

    reference: Timed
    timed: dict[int, Timed] = field(default_factory=dict)
    checks: dict[int, list[Check] | None] = field(default_factory=dict)

    @property
    def batch_size(self) -> int | None:
        """The batch size to use (``largest_passing``)."""
        return largest_passing(self.checks)

    def per_item(self, n: int) -> dict[int, float]:
        """Seconds per item of each run that fitted, for ``n`` items per run."""
        return {b: t.seconds / n for b, t in self.timed.items() if t.fits and n}


def bench_batch_sizes(path: str, run, batch_sizes, reference=None, tolerances: dict[str, float] | None = None,
                      report=None) -> PathBench:
    """``run(b)`` at every batch size, smallest first, each call measured by ``timed_call`` and its result checked
    (``batching_checks`` of ``path``) against the reference: ``reference()`` when given (the candidates: the path
    without the prompt cache, one text per pass), else the batch-1 run, which is then the reference itself.
    Batch 1 is always run. ``report(label, timed, checks)`` is called after the reference and after each run, so
    a log shows every number as soon as it is measured (the label: "reference" or the batch size)."""
    tol = tolerances or batching_tolerances()
    sizes = sorted(set(batch_sizes) | {1})
    bench = PathBench(timed_call(reference)) if reference else None
    if bench is not None and report:
        report("reference", bench.reference, None)
    for b in sizes:
        t = timed_call(lambda: run(b))
        if bench is None:                                   # batch 1 without a given reference: the reference itself
            bench = PathBench(t)
            checks = [] if t.fits else None
        else:
            checks = batching_checks(path, bench.reference.out, t.out, tol) if t.fits and bench.reference.fits else None
        bench.timed[b], bench.checks[b] = t, checks
        if report:
            report(b, t, checks)
    return bench
