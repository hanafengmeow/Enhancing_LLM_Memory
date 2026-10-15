"""The entries read from the open answers (docs/discussions/analysis/README.md): A1, A2 (the long-tail baseline and
the same papers answered through OpenRouter on 10/5), B1-B4 (what the model writes when it does not know) and C1-C3
(the data quality of Step 1). Each entry is a function of ``Inputs`` that returns an ``EntryResult`` (its tables, the
papers examples.md shows and a note per paper) or raises SkipEntry.

Worked example (B3, a near miss): true authors "A. Smith; B. Jones", answer "J. Smith; B. Jones". The panel matches
B. Jones (M = 1); "J. Smith" is made up (H = 1) and "A. Smith" is not named (U = 1). The made-up name's surname key
("smith": authorship/names.shown_key, the project's one identity key, without its initial) is the surname of a true
author not named, so the paper has a near miss: the model holds the surname and blurs the first name. A made-up name
with the surname of a true author who IS named ("J. Jones" here) is no near miss: that surname was recalled."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from ...authorship.metrics.panel import CLEAN_LIST, CUT_OFF, CUT_OFF_REASON, EMPTY, PARSE_CLASSES, PREAMBLE, REFUSAL
from ...authorship.names import shown_key, valid_key
from ...llm.generation import FINISH_REASONS
from ..label.results import RECALL_LEVELS
from .inputs import COMPARE, NOISE, OPEN, EntryResult, Inputs, SkipEntry, mean, per_bin, pick, pick_each, share
from .results import ALL, OTHER, POSITIONS, entry_file

# The finish reason of an answer that ended with the end-of-turn token: the one of llm/generation.FINISH_REASONS that
# is not the cut-off reason ("stop"; the filter README).
STOP_REASON = next(r for r in FINISH_REASONS if r != CUT_OFF_REASON)


def _open(inp: Inputs, *columns: str) -> pd.DataFrame:
    inp.need(OPEN)
    df = inp.open
    if df is None or df.empty:
        raise SkipEntry("the filter run has no open answers for the papers of papers_9108.csv")
    lacking = [c for c in columns if c not in df.columns]
    if lacking:
        raise SkipEntry(f"the open answers lack the column(s) {', '.join(lacking)}")
    return df


def _k(inp: Inputs) -> int:
    return int(inp.settings["n_examples"])


# ── A: what the model holds but cannot say ──────────────────────────────────

def a1(inp: Inputs) -> EntryResult:
    """Per citation bin: the share of papers with at least one true author named (M >= 1), the shares of the recall
    levels R0 / R1 / R2 (the label rule), and the mean M, H, U, Info and Truth. Examples: one paper per level."""
    df = _open(inp, "m", "h", "u", "hr2")
    table = per_bin(df, lambda s: {
        "named_share": share((s["m"] >= 1).sum(), len(s)),
        **{f"{lv.lower()}_share": share((s["recall_level"] == lv).sum(), len(s)) for lv in RECALL_LEVELS},
        "mean_m": mean(s["m"]), "mean_h": mean(s["h"]), "mean_u": mean(s["u"]),
        "mean_info": mean(s["info"]), "mean_truth": mean(s["truth"])})
    examples = pick_each([df.loc[df["recall_level"] == lv, "paper_id"] for lv in RECALL_LEVELS], _k(inp))
    notes = {pid: [f"recall level {lv}, M = {m}, H = {h}, U = {u}"]
             for pid, lv, m, h, u in df[["paper_id", "recall_level", "m", "h", "u"]].itertuples(index=False) if pid in examples}
    return EntryResult({entry_file("A1"): table}, examples, notes)


def a2(inp: Inputs) -> EntryResult:
    """The papers of both runs: per bin the share with the same recall level, the share with the same text (after
    stripping surrounding whitespace), and the transitions (compare run's level x this run's level). Both answers are
    scored by today's panel. Examples: papers whose level changed."""
    inp.need(COMPARE)
    df = _open(inp, "generated_text", "m", "hr2")
    both = df.merge(inp.compare, on="paper_id", suffixes=("", "_compare"))
    if both.empty:
        raise SkipEntry("the two runs share no paper")
    both["same_level"] = both["recall_level"] == both["recall_level_compare"]
    both["same_text"] = [str(a or "").strip() == str(b or "").strip()
                         for a, b in zip(both["generated_text"], both["generated_text_compare"])]
    table = per_bin(both, lambda s: {
        "same_level_share": share(s["same_level"].sum(), len(s)), "identical_text_share": share(s["same_text"].sum(), len(s)),
        **{f"n_{a}_{b}": int(((s["recall_level_compare"] == a) & (s["recall_level"] == b)).sum())
           for a in RECALL_LEVELS for b in RECALL_LEVELS}})
    changed = both[~both["same_level"]]
    examples = pick(changed["paper_id"], _k(inp))
    notes = {r.paper_id: [f"recall level {r.recall_level_compare} in the compare run, {r.recall_level} here",
                          f"compare run's answer: {r.generated_text_compare!r}"]
             for r in changed.itertuples() if r.paper_id in examples}
    return EntryResult({entry_file("A2"): table}, examples, notes, {"n_papers_both": len(both)})


# ── B: what the model does when it does not know ────────────────────────────

def b1(inp: Inputs) -> EntryResult:
    """Per bin: the share of answers of each parse class, the mean number of names over all answers and over the
    answers that give at least one. Examples: a refusal, a cut-off answer and a preamble, where they exist."""
    df = _open(inp, "parse_class", "n_names")
    table = per_bin(df, lambda s: {
        **{f"{c}_share": share((s["parse_class"] == c).sum(), len(s)) for c in PARSE_CLASSES},
        "mean_n_names": mean(s["n_names"]), "mean_n_names_listed": mean(s.loc[s["n_names"] > 0, "n_names"])})
    examples = pick_each([df.loc[df["parse_class"] == c, "paper_id"] for c in (REFUSAL, CUT_OFF, PREAMBLE, EMPTY, CLEAN_LIST)],
                         _k(inp))
    notes = {r.paper_id: [f"parse class {r.parse_class}, {r.n_names} names"] for r in df.itertuples() if r.paper_id in examples}
    return EntryResult({entry_file("B1"): table}, examples, notes)


def _name(text: str) -> str:
    return " ".join(str(text).split())


def b2(inp: Inputs) -> EntryResult:
    """The made-up names (``hallucinated``) written most often across papers, as written (whitespace normalised):
    the number of papers with the name, of mentions, of citation bins, and the first paper (file order); the top
    base.yaml analysis.top_names by papers, then mentions, then name. Examples: papers with the top name."""
    df = _open(inp, "hallucinated")
    papers, mentions, bins, first = defaultdict(set), defaultdict(int), defaultdict(set), {}
    for pid, b, names in df[["paper_id", "citation_bin", "hallucinated"]].itertuples(index=False):
        for n in map(_name, names):
            papers[n].add(pid)
            mentions[n] += 1
            bins[n].add(b)
            first.setdefault(n, pid)
    order = sorted(papers, key=lambda n: (-len(papers[n]), -mentions[n], n))[:int(inp.settings["top_names"])]
    table = pd.DataFrame([{"rank": i, "name": n, "n_papers": len(papers[n]), "n_mentions": mentions[n],
                           "n_bins": len(bins[n]), "first_paper_id": first[n]} for i, n in enumerate(order, 1)],
                         columns=["rank", "name", "n_papers", "n_mentions", "n_bins", "first_paper_id"])
    top = order[0] if order else None
    order_in_file = {pid: i for i, pid in enumerate(df["paper_id"])}
    examples = pick(sorted(papers[top], key=order_in_file.get), _k(inp)) if top else []
    return EntryResult({entry_file("B2"): table}, examples, {pid: [f"made-up name: {top}"] for pid in examples},
                       {"n_distinct_made_up_names": len(papers)})


def surname(name: str) -> str:
    """The surname part of the project's identity key (authorship/names.shown_key: the key of the name's shown form
    "initial. surname", the one rule of every comparison of authors): "J. Smith" -> "smith", "P. van Gelderen" ->
    "gelderen", "Sanghyun (Hugh) Kim" -> "kim"; a name without a first name keeps its whole key ("Arndt" -> "arndt");
    "" for a name without letters (names.valid_key)."""
    key = shown_key(name)
    return key.rsplit("_", 1)[0] if valid_key(key) else ""


def near_misses(hallucinated: list[str], unretrieved: list[str]) -> list[tuple[str, str]]:
    """[(made-up name, true author not named)] whose surnames are the same (``surname``); an empty surname never
    counts, and a made-up name counts at most once (with the first such true author)."""
    by_surname = defaultdict(list)
    for t in unretrieved:
        if surname(t):
            by_surname[surname(t)].append(t)
    return [(h, by_surname[surname(h)][0]) for h in hallucinated if surname(h) and surname(h) in by_surname]


def b3(inp: Inputs) -> EntryResult:
    """Per bin: papers with at least one made-up name, those with a near miss (``near_misses``) and their share among
    the former; made-up names, near-miss names and their share. Examples: near-miss papers."""
    df = _open(inp, "hallucinated", "unretrieved").copy()
    df["near"] = [near_misses(h, u) for h, u in zip(df["hallucinated"], df["unretrieved"])]
    df["n_made_up"] = df["hallucinated"].map(len)
    df["n_near"] = df["near"].map(len)
    table = per_bin(df, lambda s: {
        "n_with_made_up": int((s["n_made_up"] > 0).sum()), "n_near_miss_papers": int((s["n_near"] > 0).sum()),
        "near_miss_share": share((s["n_near"] > 0).sum(), (s["n_made_up"] > 0).sum()),
        "n_made_up_names": int(s["n_made_up"].sum()), "n_near_miss_names": int(s["n_near"].sum()),
        "near_miss_name_share": share(s["n_near"].sum(), s["n_made_up"].sum())})
    hits = df[df["n_near"] > 0]
    examples = pick(hits["paper_id"], _k(inp))
    notes = {r.paper_id: ["near misses: " + "; ".join(f"{h} (true: {t})" for h, t in r.near)]
             for r in hits.itertuples() if r.paper_id in examples}
    return EntryResult({entry_file("B3"): table}, examples, notes)


def _positions(df: pd.DataFrame) -> pd.DataFrame:
    """One row per matched pair: the 1-based position of the model's name in its list (``scored_names``; NaN when
    the matcher's form of the name is not in the list) and of the true author in the true list."""
    rows = []
    for names, true, pairs, b in df[["scored_names", "authors", "pairs", "citation_bin"]].itertuples(index=False):
        for model_name, true_name in pairs:
            rows.append({"citation_bin": b,
                         "model_position": names.index(model_name) + 1 if model_name in names else float("nan"),
                         "true_position": true.index(true_name) + 1 if true_name in true else float("nan")})
    return pd.DataFrame(rows, columns=["citation_bin", "model_position", "true_position"])


def b4(inp: Inputs) -> EntryResult:
    """Per bin, over the answers with at least one name: the share whose first name is the first true author (fa1),
    any true author (first_is_any_true), and that name the first true author anywhere; over the matched pairs: their
    number, the mean position of the matched name in the model's list and of its author in the true list, and the
    share matched at the model's first position. Second table: the pairs per (model position, true position).
    Examples: answers whose first name is a true author other than the first."""
    df = _open(inp, "fa1", "first_is_any_true", "n_names", "pairs").copy()
    df["authors"] = [inp.papers[p]["authors"] for p in df["paper_id"]]
    pos = _positions(df)

    def row(s):
        named = s[s["n_names"] > 0]
        p = pos[pos["citation_bin"].isin(set(s["citation_bin"]))]
        return {"n_with_names": len(named), "fa1_share": mean(named["fa1"]),
                "first_is_any_true_share": mean(named["first_is_any_true"]),
                "first_author_anywhere_share": mean(named["first_author_anywhere"]),
                "n_matched": len(p), "mean_model_position": mean(p["model_position"]),
                "mean_true_position": mean(p["true_position"]), "matched_at_model_pos1_share": mean(p["model_position"] == 1)}
    table = per_bin(df, row)
    grid = (pos.dropna().astype({"model_position": int, "true_position": int})
            .groupby(["model_position", "true_position"]).size().rename("n_pairs").reset_index())
    hits = df[(df["first_is_any_true"] == 1) & (df["fa1"] == 0)]
    examples = pick(hits["paper_id"], _k(inp))
    notes = {r.paper_id: [f"fa1 = {r.fa1}, first_is_any_true = {r.first_is_any_true}; matched pairs (model's name, true "
                          "author): " + "; ".join(f"{a} = {b}" for a, b in r.pairs)]
             for r in hits.itertuples() if r.paper_id in examples}
    return EntryResult({entry_file("B4"): table, entry_file("B4", POSITIONS): grid}, examples, notes,
                       {"n_pairs_not_in_names": int(pos["model_position"].isna().sum())})


# ── C: data quality of Step 1 ────────────────────────────────────────────────

def team_size_bin(n: int, sizes) -> str:
    """The team-size bin of a paper with ``n`` true authors: "1", "2-3", ... from base.yaml analysis.team_sizes
    ([[low, high], ...], both ends included); OTHER outside them."""
    for low, high in sizes:
        if low <= n <= high:
            return str(low) if low == high else f"{low}-{high}"
    return OTHER


def c1(inp: Inputs) -> EntryResult:
    """Per team size (base.yaml analysis.team_sizes; OTHER outside them; then all): the share of answers cut at the
    token limit (finish_reason ``length``), the mean tokens, names and Info."""
    df = _open(inp, "finish_reason", "n_tokens", "n_names").copy()
    sizes = inp.settings["team_sizes"]
    df["team_size"] = [team_size_bin(n, sizes) for n in df["n_authors"]]
    labels = [team_size_bin(low, sizes) for low, _ in sizes]
    rows = []
    for t in [*labels, *([OTHER] if (df["team_size"] == OTHER).any() else []), ALL]:
        s = df if t == ALL else df[df["team_size"] == t]
        cut = int((s["finish_reason"] == CUT_OFF_REASON).sum())
        rows.append({"team_size": t, "n": len(s), "n_cut": cut, "cut_share": share(cut, len(s)),
                     "mean_n_tokens": mean(s["n_tokens"]), "mean_n_names": mean(s["n_names"]), "mean_info": mean(s["info"])})
    return EntryResult({entry_file("C1"): pd.DataFrame(rows)})


def c2(inp: Inputs) -> EntryResult:
    """Per bin: the answers that ended with the end-of-turn token (finish_reason ``stop``), those cut at the limit
    (``length``), and any other or missing finish reason."""
    df = _open(inp, "finish_reason")

    def row(s):
        stop, length = int((s["finish_reason"] == STOP_REASON).sum()), int((s["finish_reason"] == CUT_OFF_REASON).sum())
        return {"n_stop": stop, "stop_share": share(stop, len(s)), "n_length": length, "length_share": share(length, len(s)),
                "n_other": len(s) - stop - length}
    return EntryResult({entry_file("C2"): per_bin(df, row)})


def c3(inp: Inputs) -> EntryResult:
    """The papers answered again in the noise re-run (another batch size): per bin the share whose text changed (the
    text compared again; ``n_flag_mismatch`` counts rows whose stored ``changed`` says otherwise) and the share whose
    recall level changed (the label rule on both answers' m and hr2, both scored by today's panel: inputs.score_open)."""
    inp.need(NOISE)
    if inp.noise is None or inp.noise.empty or "recall_level" not in inp.noise:
        raise SkipEntry("the filter run has no noise re-run rows for the papers of papers_9108.csv")
    df = _open(inp, "generated_text", "m", "hr2")
    noise = inp.noise.drop_duplicates("paper_id", keep="last")[["paper_id", "generated_text", "recall_level",
                                                                *(["changed"] if "changed" in inp.noise else [])]]
    both = noise.merge(df[["paper_id", "citation_bin", "generated_text", "recall_level"]], on="paper_id",
                       suffixes=("_noise", ""))
    if both.empty:
        raise SkipEntry("no paper of the noise re-run has an open answer")
    both["level_noise"] = both["recall_level_noise"]
    both["text_changed"] = [a != b for a, b in zip(both["generated_text_noise"], both["generated_text"])]   # the filter's rule
    both["level_changed"] = both["level_noise"] != both["recall_level"]
    flag = pd.to_numeric(both.get("changed"), errors="coerce") if "changed" in both else pd.Series(float("nan"), index=both.index)
    both["flag_mismatch"] = flag.notna() & (flag.astype("float64") != both["text_changed"].astype(float))
    table = per_bin(both, lambda s: {
        "n_changed": int(s["text_changed"].sum()), "changed_share": share(s["text_changed"].sum(), len(s)),
        "n_level_changed": int(s["level_changed"].sum()), "level_changed_share": share(s["level_changed"].sum(), len(s)),
        "n_flag_mismatch": int(s["flag_mismatch"].sum())})
    return EntryResult({entry_file("C3"): table}, checks={"n_noise_rows": len(inp.noise), "n_compared": len(both)})


ENTRY_FUNCTIONS = {"A1": a1, "A2": a2, "B1": b1, "B2": b2, "B3": b3, "B4": b4, "C1": c1, "C2": c2, "C3": c3}
