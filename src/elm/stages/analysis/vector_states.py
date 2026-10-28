"""The entry read from finished vectors runs (docs/discussions/analysis/README.md): E4, does the C1 direction point at
"the answer is the true list" or at "the answer is the option the model itself picks"?

On a known paper the two coincide (the model picks the true list), so the separation check of the vectors run cannot
tell them apart. They differ on an unknown paper whose multiple choice chose the same false team in at least 3 of its
4 orders (the label stage's ``mc_team_consistent_wrong``): there the true answer is one the model does not pick. For
every tune paper with stored states (states_tune.pt: ``pos`` = the mean state at the answer letter over the texts
whose letter is the true list, ``neg`` = over the texts whose letter is a false list, averaged over the paper's three
false lists) the contrast (pos - neg) is projected on every stored vector (real and label-shuffled) at every layer.

Worked example: an unknown paper that chose false team X in all 4 orders. If the vector means "true", its contrast
lies along the vector as for a known paper, only weaker (separation above 0.5). If it means "what I pick", the contrast
of the list X points the other way, and the paper's separation falls below the other unknown papers' (at or under
0.5). The stored states average X with the two false lists the model did not pick, so a "what I pick" effect is
diluted by them: a clear gap between the two unknown subsets is evidence for "what I pick"; no gap does not rule it
out."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...authorship.metrics.nonparametric import quantile_interval, resamples
from ..label.results import KNOWN, UNKNOWN
from ..vectors.results import REAL, load_states, load_vectors
from .inputs import EntryResult, Inputs, SkipEntry
from .results import E4_SUBSETS, entry_file

# The subsets of E4 (results.E4_SUBSETS): the known tune papers, and the unknown ones split by consistent_wrong. The
# groups are the split's as states_tune.pt stores them, read with today's names (vectors/results.load_states).
KNOWN_SUBSET, UNKNOWN_PICKS_FALSE, UNKNOWN_OTHER = E4_SUBSETS


def subsets(groups: list, consistent_wrong: list) -> dict[str, np.ndarray]:
    """The row masks of the three subsets over the stored tune papers (in the states' order)."""
    g = np.asarray(groups, dtype=object)
    cw = np.asarray([v is True or str(v) == "True" for v in consistent_wrong])
    return {KNOWN_SUBSET: g == KNOWN, UNKNOWN_PICKS_FALSE: (g == UNKNOWN) & cw,
            UNKNOWN_OTHER: (g == UNKNOWN) & ~cw}


def quantiles(level: float) -> tuple[float, float]:
    """The two ends of a two-sided ``level`` interval, rounded to 12 digits: 0.95 gives exactly (0.025, 0.975). Not
    authorship/metrics/nonparametric.two_sided, whose 0.025000000000000022 for 0.95 moves the interpolated ends in the
    last digits (e.g. 14 papers, seed 3, in test_vector_states.py: 0.21250000000000313 instead of ...008), so the
    finished E4 run of 2026-10-17 rebuilds the same."""
    tail = round((1 - level) / 2, 12)
    return tail, round(1 - tail, 12)


def bootstrap_interval(positive: np.ndarray, n_bootstrap: int, rng: np.random.Generator, level: float) -> tuple[float, float]:
    """The two-sided ``level`` percentile interval of the share of True in ``positive`` over ``n_bootstrap`` resamples
    (authorship/metrics/nonparametric: all of them in one draw from ``rng``, as E4 always drew them; NaN, NaN when
    empty, with nothing drawn)."""
    if len(positive) == 0:
        return float("nan"), float("nan")
    n = len(positive)
    shares = [positive[idx].mean(axis=1) for idx in resamples(n, n_bootstrap, rng, chunk_cells=n * n_bootstrap)]
    return quantile_interval(shares, *quantiles(level))


def run_rows(ref: str, states: dict, vectors: list[dict], masks: dict[str, np.ndarray], n_bootstrap: int,
             rng: np.random.Generator, level: float) -> list[dict]:
    """One row per vector, layer and subset of one vectors run: papers, separation (share with a positive
    projection), its bootstrap interval and the mean projection."""
    rows = []
    n_layers = states["pos"].shape[1]
    for L in range(n_layers):
        contrast = (states["pos"][:, L].float() - states["neg"][:, L].float()).numpy()       # [n_papers, d]
        for v in vectors:
            proj = contrast @ v["vector"][L].numpy()
            for name, m in masks.items():
                x = proj[m]
                low, high = bootstrap_interval(x > 0, n_bootstrap, rng, level)
                rows.append({"vectors_run": ref, "vector": v["name"], "kind": v["kind"], "layer": L, "subset": name,
                             "n": int(m.sum()), "separation": float((x > 0).mean()) if len(x) else float("nan"),
                             "ci_low": low, "ci_high": high, "mean_projection": float(x.mean()) if len(x) else float("nan")})
    return rows


def e4(inp: Inputs) -> EntryResult:
    """Per vectors run, vector, layer and subset (known papers; unknown papers that chose the same false team in >= 3
    orders; the other unknown papers): the separation of the tune papers' stored contrasts along the vector, with a bootstrap
    interval (base.yaml analysis.n_bootstrap, analysis.bootstrap_seed, analysis.ci_level). The subsets use the split's groups as the
    states store them and the label stage's consistent_wrong of the filter run. No examples (no answer text)."""
    if not inp.vectors_runs:
        raise SkipEntry("no vectors run named (vectors_runs)")
    labels = inp.labels().set_index("paper_id")
    rng = np.random.default_rng(int(inp.settings["bootstrap_seed"]))
    rows, checks = [], {}
    for ref in inp.vectors_runs:
        states = load_states(ref)
        if not states:
            checks[ref] = "no states_tune.pt"
            continue
        ids = list(states["paper_ids"])
        unlabelled = [p for p in ids if p not in labels.index]
        if unlabelled:
            raise SkipEntry(f"{ref}: {len(unlabelled)} tune papers of states_tune.pt have no label in the filter run "
                            f"(e.g. {unlabelled[0]}): another filter run than the split's")
        masks = subsets(states["groups"], labels.loc[ids, "mc_team_consistent_wrong"].tolist())
        vectors = load_vectors(ref)
        rows += run_rows(ref, states, vectors, masks, int(inp.settings["n_bootstrap"]), rng, float(inp.settings["ci_level"]))
        checks[ref] = {name: int(m.sum()) for name, m in masks.items()} | {"n_vectors": len(vectors),
                                                                          "n_real": sum(v["kind"] == REAL for v in vectors)}
        del states
    if not rows:
        raise SkipEntry(f"no vectors run has stored tune states: {checks}")
    return EntryResult({entry_file("E4"): pd.DataFrame(rows)}, checks={"papers": checks})


ENTRY_FUNCTIONS = {"E4": e4}
