"""E7, direction cosines (docs/discussions/analysis/README.md; user, 2026-11-05): two questions about where CAA's
direction could be replaced by one that carries more, both answered on stored tensors with no model (a CPU job).

(1) Per citation bin and per group of the build papers: does a bin's own mean difference point where the others' do?
From the per-paper C1 differences a vectors run was built from (vectors/results.load_diffs: ``diff`` bf16
``[n_papers, n_layers, d]``, the state at the answer letter for the true list minus for a false list, per build paper)
the mean over the papers of one subset (a citation bin of data/prepared/, or a group of the file: known, notsure,
recalled) is compared, per layer, with the mean over the OTHER papers (``cosine_leave_out``: the big bins would
dominate a mean that includes them) and with the mean over every paper (``cosine_all``: the shared vector steering
used). The null of ``cosine_leave_out``: ``n_bootstrap`` random subsets of the same size drawn from all papers, the
same cosine; its mean and ``ci_level`` quantiles. A bin whose cosine sits inside the null is a random sample of the
shared direction; one far below it carries a direction of its own.

(2) In the model's own answers: does "about to write a true name" minus "about to write a made-up name" point along
CAA's vector? From a finished E6 run's hidden states (recall_states/measure.load_states: ``hidden`` bf16
``[n_names, 3, n_layers, d]`` at the token before each name, its first and its last token) the mean state of the true
names minus the mean state of the made-up names, per read position and layer, for every name and for the names at list
position 2 or later (recall_states/tables.subset_rows: the first name's "before" token is always the prompt's last
token), is compared with every real vector of the vectors run (``cosine``). Its null: the kinds permuted within each
paper ``n_bootstrap`` times (recall_states/probe.shuffled_labels). ``direction_norm`` next to the vector's
``natural_norm`` says how large that gap is against the push the steering gave.

Worked example (test_direction_cosines.py): 6 papers whose differences are e0 plus noise, 2 of them in bin 3-4 with
differences along e1: bin 3-4's cosine_leave_out is near 0 and far below its null (random pairs of the 6 have
cosine near 1 with the rest), the other bins' sit inside it. Names whose true states carry +e0 and made-up states
-e0 give a direction along e0: cosine 1 with a vector e0 and about 0 under shuffled kinds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...authorship.metrics.nonparametric import quantile_interval
from ...authorship.papers import bins_in_order
from ...common.runs import resolve_run, run_ref
from ..label.results import GROUPS
from ..vectors.results import REAL, diffs_source, load_diffs, load_vectors
from .inputs import EntryResult, Inputs, SkipEntry
from .recall_states.measure import READ_AT, load_states
from .recall_states.names import TRUE
from .recall_states.probe import shuffled_labels
from .recall_states.tables import SWEEP_SUBSETS, subset_rows
from .results import RECALL, entry_file
from .vector_states import quantiles

BIN, GROUP = "bin", "group"          # e7.csv ``subset_kind``: a citation bin of the papers file, or a group of the differences file
RECALL_STATES = "recall_states_run"  # the input of part (2) (Inputs.missing names it when it is not there)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine between ``a`` ``[k, d]`` and ``b`` (``[d]`` for every row, or ``[k, d]`` row by row); a zero row gives 0."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    dot = (a * b).sum(axis=1)
    return dot / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def subsets_of(paper_ids: list, groups: list, papers: dict[str, dict]) -> list[tuple[str, str, np.ndarray]]:
    """``(subset_kind, subset, row mask)`` for every citation bin present (base.yaml order), then every group present
    (label/results.GROUPS order); ValueError naming a paper the papers file lacks (another papers file)."""
    missing = [p for p in paper_ids if p not in papers]
    if missing:
        raise ValueError(f"{len(missing)} papers of the differences are not in the papers file (e.g. {missing[0]})")
    bins = np.asarray([papers[p]["citation_bin"] for p in paper_ids], dtype=object)
    grp = np.asarray(list(groups), dtype=object)
    out = [(BIN, b, bins == b) for b in bins_in_order(bins)]
    out += [(GROUP, g, grp == g) for g in GROUPS if (grp == g).any()]
    return out


def random_subsets(n_papers: int, size: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """``[n_draws, n_papers]`` 0/1 rows, each marking ``size`` papers drawn without replacement."""
    ind = np.zeros((n_draws, n_papers), dtype=np.float32)
    for r in range(n_draws):
        ind[r, rng.choice(n_papers, size, replace=False)] = 1.0
    return ind


def bin_rows(vectors_run: str, diffs_run: str, data: dict, papers: dict[str, dict], n_draws: int, rng: np.random.Generator,
             level: float) -> tuple[list[dict], dict]:
    """The rows of e7.csv for one differences file (``data``: load_diffs) and the counts for run.json. The random
    subsets are drawn once per subset (before the layers), so every layer's null uses the same draws."""
    diff, ids = data["diff"], list(data["paper_ids"])
    n_papers, n_layers = diff.shape[0], diff.shape[1]
    subsets = subsets_of(ids, data["groups"], papers)
    draws = {name: random_subsets(n_papers, int(m.sum()), n_draws, rng) for _, name, m in subsets if 0 < m.sum() < n_papers}
    q_low, q_high = quantiles(level)
    rows = []
    for L in range(n_layers):
        x = diff[:, L].float().numpy()                              # [n_papers, d]; the stored scale cancels in a cosine
        total = x.sum(axis=0)
        for kind, name, m in subsets:
            n = int(m.sum())
            own = x[m].sum(axis=0) / n
            row = {"vectors_run": vectors_run, "diffs_run": diffs_run, "subset_kind": kind, "subset": name, "n": n,
                   "n_papers": n_papers, "layer": L, "cosine_leave_out": float("nan"), "cosine_all": float(cosine_rows(own, total / n_papers)[0]),
                   "null_mean": float("nan"), "null_low": float("nan"), "null_high": float("nan"), "n_null": 0}
            if name in draws:
                row["cosine_leave_out"] = float(cosine_rows(own, (total - own * n) / (n_papers - n))[0])
                sums = draws[name] @ x                                # [n_draws, d]: the drawn subsets' sums
                null = cosine_rows(sums / n, (total - sums) / (n_papers - n))
                low, high = quantile_interval([null], q_low, q_high)
                row.update(null_mean=float(null.mean()), null_low=low, null_high=high, n_null=int(len(null)))
            rows.append(row)
    counts = {"n_papers": n_papers, "n_layers": n_layers, "d": int(diff.shape[2]),
              "subsets": {f"{k}:{name}": int(m.sum()) for k, name, m in subsets}, "n_null": n_draws}
    return rows, counts


def recall_rows(recall_run: str, vectors_run: str, vectors: list[dict], table: pd.DataFrame, hidden, n_shuffles: int,
                rng: np.random.Generator, level: float) -> tuple[list[dict], dict]:
    """The rows of e7_recall.csv: per subset (every probed name; names at list position 2+), read position, layer
    and real vector the cosine of mean(true states) - mean(made-up states) with the vector, with the null of the kinds
    permuted within each paper ``n_shuffles`` times (the same permutations at every position, layer and vector)."""
    n_layers, d = hidden.shape[2], hidden.shape[3]
    bad = [v["name"] for v in vectors if tuple(v["vector"].shape) != (n_layers, d)]
    if bad:
        raise ValueError(f"vectors {bad} of {vectors_run} are not [{n_layers}, {d}] like the states of {recall_run}: another model or layer count")
    q_low, q_high = quantiles(level)
    rows, counts = [], {}
    for subset in SWEEP_SUBSETS:
        m = subset_rows(table, subset)
        kinds = table.loc[m, "kind"].to_numpy()
        y = (kinds == TRUE).astype(float)
        if y.sum() == 0 or (1 - y).sum() == 0:
            counts[subset] = {"n_true": int(y.sum()), "n_made_up": int((1 - y).sum()), "note": "one kind only: no direction"}
            continue
        labels = np.stack([y] + [shuffled_labels(y, table.loc[m, "paper_id"].to_numpy(), rng) for _ in range(n_shuffles)])
        weights = labels / labels.sum(axis=1, keepdims=True) - (1 - labels) / (1 - labels).sum(axis=1, keepdims=True)
        counts[subset] = {"n_names": int(m.sum()), "n_true": int(y.sum()), "n_made_up": int((1 - y).sum())}
        for k, read_at in enumerate(READ_AT):
            for L in range(n_layers):
                h = hidden[np.flatnonzero(m), k, L].float().numpy()         # [n_names, d]
                directions = weights.astype(np.float32) @ h                   # row 0: the real direction; then the shuffles
                for v in vectors:
                    cos = cosine_rows(directions, v["vector"][L].numpy())
                    low, high = quantile_interval([cos[1:]], q_low, q_high) if n_shuffles else (float("nan"), float("nan"))
                    rows.append({"recall_states_run": recall_run, "vectors_run": vectors_run, "vector": v["name"], "subset": subset,
                                 "read_at": read_at, "layer": L, "n_true": int(y.sum()), "n_made_up": int((1 - y).sum()),
                                 "cosine": float(cos[0]), "null_mean": float(cos[1:].mean()) if n_shuffles else float("nan"),
                                 "null_low": low, "null_high": high, "n_null": n_shuffles,
                                 "direction_norm": float(np.linalg.norm(directions[0])), "natural_norm": float(v["natural_norm"][L])})
    counts.update(n_layers=n_layers, d=d, n_vectors=len(vectors))
    return rows, counts


def e7(inp: Inputs) -> EntryResult:
    """Both parts for every vectors run named (base.yaml analysis.n_bootstrap draws, analysis.bootstrap_seed,
    analysis.ci_level): e7.csv from the differences each run was built from, when the clone holds them; e7_recall.csv
    from the E6 run named by ``recall_states_run`` and the runs' real vectors. A part whose input is not there is noted in
    checks and left out; an input that does not fit (another papers file, states of another width) skips the entry, so a
    run never holds one table in place of two by mistake; SkipEntry too when neither part has its input."""
    if not inp.vectors_runs:
        raise SkipEntry("no vectors run named (vectors_runs)")
    n_draws, level = int(inp.settings["n_bootstrap"]), float(inp.settings["ci_level"])
    seed = int(inp.settings["bootstrap_seed"])
    rng_bins = np.random.default_rng(seed)             # the stream the finished run 2026-11-05 drew its bins null from (unchanged)
    rng_recall = np.random.default_rng([seed, 1])      # part 2's own stream: its draws do not depend on part 1 running
    bins, recall, checks = [], [], {"bins": {}, "recall": {}}
    for ref in inp.vectors_runs:
        data = load_diffs(ref)
        if not data:
            checks["bins"][ref] = "the differences file is not here (git-ignored; fetch it from the backup, docs/offsite_data.md)"
            continue
        try:
            rows, counts = bin_rows(ref, diffs_run_of(ref), data, inp.papers, n_draws, rng_bins, level)
        except ValueError as e:                       # another papers file: the whole entry is skipped, never one table written
            raise SkipEntry(f"{ref}: {e}") from None
        bins += rows
        checks["bins"][ref] = counts
        del data
    if inp.recall_states_run is None:
        checks["recall"] = inp.missing.get(RECALL_STATES, "no recall_states_run named")
    else:
        table, tensors = load_states(resolve_run(inp.recall_states_run))
        for ref in inp.vectors_runs:
            try:
                rows, counts = recall_rows(inp.recall_states_run, ref, load_vectors(ref, kind=REAL), table, tensors["hidden"],
                                           n_draws, rng_recall, level)
            except ValueError as e:                   # states of another width or layer count: the whole entry is skipped
                raise SkipEntry(f"{inp.recall_states_run} with {ref}: {e}") from None
            recall += rows
            checks["recall"][ref] = counts
        del tensors
    tables = {}
    if bins:
        tables[entry_file("E7")] = pd.DataFrame(bins)
    if recall:
        tables[entry_file("E7", RECALL)] = pd.DataFrame(recall)
    if not tables:
        raise SkipEntry(f"neither part of E7 could be computed: {checks}")
    return EntryResult(tables, checks=checks)


def diffs_run_of(ref: str) -> str:
    """The reference of the run whose differences file ``ref`` was built from (its ``settings.diffs_run``, else itself)."""
    return run_ref(diffs_source(ref)[0])


ENTRY_FUNCTIONS = {"E7": e7}
