"""The entries read from the multiple choice (docs/discussions/analysis/README.md): D1 (recognition per bin), D2
(letter bias), D3 (the two draws of the false lists) and D4 (the target group). D1, D3 and D4 take every label from
the label stage's own rules (label/results.label_papers and pass_agreement; base.yaml -> label), never from a copy:
an order counts as won only when the true letter is likeliest AND the letter mass is at least label.letter_mass_min,
a paper passes with a >= 3 of its 4 team orders (strong: a = 4), and target = R0 or R1 and a pass.

Worked example (D1, D4): a paper of bin 0-2 with M = 0 (R0) whose true list wins orders 0, 1 and 3 and loses order 2
has a = 3: it passes (not strong) and is a target. A paper that wins all four orders but whose order 2 has a letter
mass of 0.4 also has a = 3."""

from __future__ import annotations

import pandas as pd

from ...authorship.papers import bins_in_order
from ...authorship.questions.mc4 import LETTERS4
from ..label.results import CONTROL, EXCLUDED, GUARD, PASSING, R0, R1, STRONG, TARGET, TIGHT, pass_agreement
from ..prepare.results import KIND_TEAM, KIND_TEAM_B, N_ORDERS
from .inputs import EntryResult, Inputs, SkipEntry, mean, per_bin, pick, share
from .results import ALL, NONE_LETTER, entry_file


def _k(inp: Inputs) -> int:
    return int(inp.settings["n_examples"])


def _mc_note(r) -> str:
    return f"team question: a = {r.mc_team_a} of 4 orders, mean p(true) = {r.mc_team_p_true:.3f}, outcome {r.mc_team_outcome}"


def d1(inp: Inputs) -> EntryResult:
    """Per bin, over the papers with an open answer: those with all four team orders (complete), those passing
    (a >= 3; strong a = 4) and their shares among the complete ones, the mean a and the mean probability of the true
    letter over the complete ones, and the pass share under the tightened rule. Examples: passing papers."""
    df = inp.labels()

    def row(s):
        c = s[s["mc_orders_complete"].astype(bool)]
        n_pass, n_strong = int(c["mc_team_outcome"].isin(PASSING).sum()), int((c["mc_team_outcome"] == STRONG).sum())
        return {"n_complete": len(c), "n_pass": n_pass, "pass_share": share(n_pass, len(c)), "n_strong": n_strong,
                "strong_share": share(n_strong, len(c)), "mean_a": mean(c["mc_team_a"]), "mean_p_true": mean(c["mc_team_p_true"]),
                "pass_share_tight": share(c[f"mc_team_outcome{TIGHT}"].isin(PASSING).sum(), len(c))}
    passing = df[df["mc_team_outcome"].isin(PASSING)]
    examples = pick(passing["paper_id"], _k(inp))
    return EntryResult({entry_file("D1"): per_bin(df, row)}, examples,
                       {r.paper_id: [_mc_note(r)] for r in passing.itertuples() if r.paper_id in examples})


def d2(inp: Inputs) -> EntryResult:
    """Per kind asked and per letter (A-D, then NONE_LETTER for an order with no letter): the orders, how often the
    letter was chosen (the stored ``chosen``, the argmax letter) and its share, the mean probability of the letter,
    the orders whose true list sat at the letter and the share of those answered right (the stored ``correct``).
    Examples: team papers whose chosen letter is the same in all four orders."""
    if not inp.mc or all(v is None or v.empty for v in inp.mc.values()):
        inp.kind(KIND_TEAM)               # SkipEntry naming the missing input or kind
    rows = []
    for kind, mc in inp.mc.items():
        if mc is None or mc.empty:
            continue
        chosen = mc["chosen"].where(mc["chosen"].isin(LETTERS4), NONE_LETTER) if "chosen" in mc else pd.Series(NONE_LETTER, index=mc.index)
        for letter in (*LETTERS4, NONE_LETTER):
            here = mc[mc["correct_label"] == letter] if "correct_label" in mc else mc.iloc[:0]
            probs = [p.get(letter) if isinstance(p, dict) else None for p in mc.get("probs", pd.Series(dtype=object))]
            rows.append({"kind": kind, "letter": letter, "n_orders": len(mc), "n_chosen": int((chosen == letter).sum()),
                         "chosen_share": share((chosen == letter).sum(), len(mc)),
                         "mean_prob": mean(probs) if letter != NONE_LETTER else float("nan"),
                         "n_true_here": len(here), "accuracy_true_here": mean(here["correct"]) if "correct" in here else float("nan")})
    examples, notes = [], {}
    team = inp.mc.get(KIND_TEAM)
    if team is not None and not team.empty and "chosen" in team:
        same = team.groupby("paper_id")["chosen"].agg(lambda c: len(c) == N_ORDERS and c.isin(LETTERS4).all() and c.nunique() == 1)
        examples = pick([pid for pid in team["paper_id"].drop_duplicates() if same.get(pid) and pid in inp.papers], _k(inp))
        for pid in examples:
            t = team[team["paper_id"] == pid].sort_values("order_index")
            notes[pid] = ["chosen letter per order: " + ", ".join(f"order {o}: {c} (true {L})" for o, c, L in
                                                                 zip(t["order_index"], t["chosen"], t["correct_label"]))]
    return EntryResult({entry_file("D2"): pd.DataFrame(rows)}, examples, notes)


def d3(inp: Inputs) -> EntryResult:
    """Per bin, over the papers with the second draw (team_b): the papers compared (both outcomes complete), pass
    under both draws / one / neither, the agreement share, Cohen's kappa of the pass label and the share strong under
    both (label/results.pass_agreement). Examples: papers that pass under one draw only."""
    inp.kind(KIND_TEAM_B)
    df = inp.labels()
    df = df[df["mc_team_b_a"].notna()]
    if df.empty:
        raise SkipEntry("no paper with an open answer has team_b orders")
    out = [{"bin": b, **pass_agreement(df if b == ALL else df[df["citation_bin"] == b])}
           for b in [*bins_in_order(df["citation_bin"]), ALL]]
    one = df[df["pass_agree"] == "one"]
    examples = pick(one["paper_id"], _k(inp))
    notes = {r.paper_id: [_mc_note(r), f"second draw: a = {r.mc_team_b_a} of 4, outcome {r.mc_team_b_outcome}"]
             for r in one.itertuples() if r.paper_id in examples}
    return EntryResult({entry_file("D3"): pd.DataFrame(out)}, examples, notes)


def d4(inp: Inputs) -> EntryResult:
    """Per bin: the target group (R0 or R1 and a pass, the label stage's ``group``), its share and its R0 / R1 parts,
    the other groups, and the target group under the tightened rule (``group_tight``). Examples: target papers."""
    df = inp.labels()

    def row(s):
        t = s[s["group"] == TARGET]
        tight = int((s[f"group{TIGHT}"] == TARGET).sum())
        return {"n_target": len(t), "target_share": share(len(t), len(s)), "n_target_r0": int((t["recall_level"] == R0).sum()),
                "n_target_r1": int((t["recall_level"] == R1).sum()), "n_control": int((s["group"] == CONTROL).sum()),
                "n_guard": int((s["group"] == GUARD).sum()), "n_excluded": int((s["group"] == EXCLUDED).sum()),
                "n_target_tight": tight, "target_share_tight": share(tight, len(s))}
    targets = df[df["group"] == TARGET]
    examples = pick(targets["paper_id"], _k(inp))
    notes = {r.paper_id: [f"recall level {r.recall_level} (M = {r.m}, HR2 = {r.hr2:.2f}); " + _mc_note(r)]
             for r in targets.itertuples() if r.paper_id in examples}
    return EntryResult({entry_file("D4"): per_bin(df, row)}, examples, notes)


ENTRY_FUNCTIONS = {"D1": d1, "D2": d2, "D3": d3, "D4": d4}
