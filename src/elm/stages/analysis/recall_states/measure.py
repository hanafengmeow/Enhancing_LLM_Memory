"""The GPU part of E6: the model's own answer teacher-forced after the open question it answered (the filter
stage's prompt, filter/results.open_prompt: the open question in the chat template, thinking off as models.yaml says),
and three readings at three positions of every labelled name (names.py): the token BEFORE the name's first token
(the "; " before it, or the last prompt token for the first name: the state that has to decide what comes next),
the name's FIRST token and its LAST token (``READ_AT``).

Per position: (a) every head's attention onto the title tokens of the prompt (llm/attention.py, eager attention one
layer at a time); (b) the residual-stream hidden state of every layer (llm/states.py); and at the position before
the name only (c) the logit lens of the name's actual first token: its rank, log p and the distribution's entropy
at every layer (states.logit_lens, in float32 with the lm_head cast once, ``lens_weight``: 3.1 GB on the GPU for
Qwen3-32B, so bf16 ties do not decide the rank; the last layer's entropy is the model's real next-token entropy,
the baseline). The answer is joined to the prompt by the gap stage's rule (llm/scoring.candidate_offsets: the
prompt's tokens unchanged, else the answer tokenised apart and ``fallback`` noted), and each name's characters
become its tokens through their offsets (scoring.span_tokens). The row is a re-tokenisation of the stored text, so
its token count is compared with the count the filter run stored for the answer (``n_tokens``): a row whose count
differs is flagged (``retokenised``, counted in ``n_retokenised``): its "first token" may not be the one the model
wrote. A paper whose title cannot be found in its prompt (none expected) is left out and counted.

One eager forward pass per batch with both hooks (attention.states_and_mass_of_ids: the states and the attention
weights from the same kernel), ``batch_size`` rows each, left-padded. Memory above the model (Qwen3-32B, 64 layers,
64 heads, 5,120 dims, 8 rows of about 300 tokens): one layer's attention weights, about 0.2 GB; the lens weight in
float32, 3.1 GB, and its logits, 2 x 8 x 64 layers x 152k in float32 with their log-softmax, about 1.2 GB; the
captured states on the CPU. Output: the names table (results.E6_NAME_COLUMNS) and the tensors ``hidden``
[n_names, 3, n_layers, d] and ``attention`` [n_names, 3, n_layers, n_heads], both stored in the model's dtype
(torch.bfloat16: float16 caps at 65,504 and Qwen's delimiter activations pass it; e6_hidden.pt is about 3.2 GB for
1,630 names of a 32B model: not in git), ``lens_rank``, ``lens_logp``, ``entropy`` [n_names, n_layers]
(e6_readouts.pt), saved atomically and refused when any value is not finite, each row indexed by (paper_id,
name_index) like the table."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from ....common.files import save_tensor_atomic, write_text_atomic
from ....llm.attention import states_and_mass_of_ids
from ....llm.scoring import candidate_offsets, span_tokens
from ....llm.states import LENS_KEYS, lens_weight, logit_lens
from ...filter.results import open_prompt
from ..results import E6_NAME_COLUMNS, NAMES, entry_file
from .labels import PANEL_KIND
from .names import Name, first_author_full_name, surname, surname_count

READ_AT = ("before", "first", "last")      # the three positions read per name, in the tensors' second axis
BEFORE, FIRST, LAST = READ_AT
HIDDEN_FILE, READOUTS_FILE = "e6_hidden.pt", "e6_readouts.pt"
HIDDEN_DTYPE = ATTENTION_DTYPE = torch.bfloat16     # the model's own dtype (code.md: never float16)
LENS_TENSORS = dict(zip(LENS_KEYS, ("lens_rank", "lens_logp", "entropy")))   # states.logit_lens key -> stored tensor
TENSOR_KEYS = ("hidden", "attention", *LENS_TENSORS.values())
INDEX_KEYS = ("paper_ids", "name_index")   # the index of the tensors' first axis, the same as the names table's rows


@dataclass
class RowPlan:
    """One teacher-forced row: the paper, its tokens (prompt + answer), the prompt's length, the title's tokens
    ``[start, end)``, whether the answer was tokenised apart and whether its token count differs from the filter
    run's, its labelled names and, per name, its tokens ``[first, last]`` in the row and its first token's id."""

    paper: dict
    ids: list[int]
    n_prompt: int
    title_span: tuple[int, int]
    fallback: bool
    retokenised: bool
    names: list[Name]
    spans: list[tuple[int, int]]
    first_ids: list[int]

    def positions(self) -> list[int]:
        """The read positions, three per name in READ_AT order: before, first, last."""
        return [p for f, l in self.spans for p in (f - 1, f, l)]


def plan_row(tokenizer, paper: dict, text: str, names: list[Name], counts: dict, n_tokens: int | None = None) -> RowPlan | None:
    """The row of one mixed answer: the prompt and the answer joined (candidate_offsets), the title's tokens and each
    name's tokens. None when the title is not in the prompt (``counts["n_papers_no_title"]``); a name whose characters
    map to no token is left out (``counts["n_no_token"]``); an answer tokenised apart counts in ``n_fallback``; an
    answer whose tokens are not as many as the filter run stored (``n_tokens``, None: not compared) counts in
    ``n_retokenised`` and is flagged."""
    prompt = open_prompt(tokenizer, paper["title"], paper["year"])
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids = enc["input_ids"]
    at = prompt.find(paper["title"])
    title = span_tokens([tuple(o) for o in enc["offset_mapping"]], at, at + len(paper["title"])) if at >= 0 else None
    if title is None:
        counts["n_papers_no_title"] += 1
        return None
    answer_ids, offsets, fallback = candidate_offsets(tokenizer, prompt, prompt_ids, text)
    counts["n_fallback"] += int(fallback)
    retokenised = n_tokens is not None and int(n_tokens) != len(answer_ids)
    counts["n_retokenised"] += int(retokenised)
    n = len(prompt_ids)
    kept, spans, first_ids = [], [], []
    for name in names:
        span = span_tokens(offsets, name.char_start, name.char_end)
        if span is None:
            counts["n_no_token"] += 1
            continue
        kept.append(name)
        spans.append((n + span[0], n + span[1]))
        first_ids.append(answer_ids[span[0]])
    return RowPlan(paper, prompt_ids + answer_ids, n, (title[0], title[1] + 1), fallback, retokenised, kept, spans, first_ids)


def name_rows(tokenizer, plan: RowPlan, surnames) -> list[dict]:
    """The names table's rows of one plan (E6_NAME_COLUMNS): the paper, the name, its kind (the panel's, also kept as
    ``panel_kind``: the CPU part relabels ``kind``, labels.py), its surname and how many true authors of the other
    papers have it (names.surname_count from ``surnames``, the counts over all papers), the paper's first-author flag,
    its characters (and how they were found) and tokens, the token before it and its first token as text, the
    prompt's and the answer's lengths, the title's tokens, the row's flags."""
    ids, n = plan.ids, plan.n_prompt
    rows = []
    for name, (f, l), first_id in zip(plan.names, plan.spans, plan.first_ids):
        sn = surname(name.name)
        rows.append({"paper_id": plan.paper["paper_id"], "citation_bin": plan.paper.get("citation_bin"), "group": plan.paper.get("group"),
                     "name_index": name.name_index, "position": name.position, "n_names": name.n_names, "name": name.name,
                     "kind": name.kind, PANEL_KIND: name.kind, "true_author": name.true_author, "surname": sn,
                     "surname_count": surname_count(sn, plan.paper["authors"], surnames),
                     "first_author_full_name": first_author_full_name(plan.paper), "char_start": name.char_start,
                     "char_end": name.char_end, "span_kind": name.span_kind, "token_start": f - n, "token_end": l - n,
                     "n_name_tokens": l - f + 1, "before_token": tokenizer.decode([ids[f - 1]]), "first_token": tokenizer.decode([first_id]),
                     "first_token_id": int(first_id), "n_prompt_tokens": n, "n_answer_tokens": len(ids) - n,
                     "title_token_start": plan.title_span[0], "title_token_end": plan.title_span[1], "fallback": int(plan.fallback),
                     "retokenised": int(plan.retokenised)})
    return rows


@torch.no_grad()
def measure(model, tokenizer, plans: list[RowPlan], surnames, batch_size: int) -> tuple[pd.DataFrame, dict]:
    """The names table and the tensors (TENSOR_KEYS and INDEX_KEYS) of every name of ``plans``, ``batch_size`` rows
    per forward pass (module docstring). A plan without a name contributes nothing."""
    plans = [p for p in plans if p.names]
    rows: list[dict] = []
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in TENSOR_KEYS}
    n_layers = len(model.model.layers)
    weight = lens_weight(model)
    for b in range(0, len(plans), batch_size):
        batch = plans[b:b + batch_size]
        states, masses = states_and_mass_of_ids(model, tokenizer, [p.ids for p in batch], [p.positions() for p in batch],
                                                [p.title_span for p in batch], batch_size=batch_size)
        for plan, h, a in zip(batch, states, masses):
            k = len(plan.spans)
            h = h.view(k, len(READ_AT), n_layers, -1)
            lens = logit_lens(model, h[:, READ_AT.index(BEFORE)], plan.first_ids, batch_size=2 * batch_size, weight=weight)
            parts["hidden"].append(h.to(HIDDEN_DTYPE))
            parts["attention"].append(a.view(k, len(READ_AT), n_layers, -1).to(ATTENTION_DTYPE))
            for key, name in LENS_TENSORS.items():
                parts[name].append(lens[key].to(torch.int32) if key == "rank" else lens[key])
            rows += name_rows(tokenizer, plan, surnames)
    table = pd.DataFrame(rows, columns=list(E6_NAME_COLUMNS))
    tensors = {k: (torch.cat(v) if v else torch.empty(0)) for k, v in parts.items()}
    tensors.update({"paper_ids": table["paper_id"].tolist(), "name_index": table["name_index"].tolist()})
    return table, tensors


# ── the stored files ─────────────────────────────────────────────────────────

def states_files(run_dir: str | Path) -> dict[str, Path]:
    """The three files the GPU part leaves: the names table, the hidden states, the readouts."""
    run_dir = Path(run_dir)
    return {"names": run_dir / entry_file("E6", NAMES), "hidden": run_dir / HIDDEN_FILE, "readouts": run_dir / READOUTS_FILE}


def has_states(run_dir: str | Path) -> bool:
    return all(f.exists() for f in states_files(run_dir).values())


def check_finite(tensors: dict) -> None:
    """ValueError naming the tensor, the name, the read position and the layer of the first value that is not finite
    (an overflow or a NaN would make that layer's probe NaN, and the stored tensor could not be repaired). Tested in
    the tensor's own dtype: no float32 copy of the 3.2 GB bfloat16 hidden states."""
    for key in TENSOR_KEYS:
        t = tensors[key]
        if not t.is_floating_point() or t.numel() == 0:
            continue
        bad = (~torch.isfinite(t)).nonzero()
        if len(bad):
            where = bad[0].tolist()
            place = f"name {where[0]}, position {READ_AT[where[1]]}, layer {where[2]}" if t.dim() == 4 else f"name {where[0]}, layer {where[1]}"
            raise ValueError(f"E6 {key} holds a value that is not finite at {place} ({len(bad)} such values): not saved")


def save_states(run_dir: str | Path, table: pd.DataFrame, tensors: dict) -> dict[str, Path]:
    """The tensors (``check_finite`` first: nothing is written when a value is not finite) and the names table, each
    through a temporary file and a rename: ``hidden`` alone in e6_hidden.pt (the big one), the rest with the index
    in e6_readouts.pt, the table last (its presence says the states are written, ``has_states``). Returns the files."""
    check_finite(tensors)
    files = states_files(run_dir)
    index = {k: list(tensors[k]) for k in INDEX_KEYS}
    save_tensor_atomic(files["hidden"], {"hidden": tensors["hidden"], "read_at": list(READ_AT), **index})
    save_tensor_atomic(files["readouts"], {**{k: tensors[k] for k in TENSOR_KEYS if k != "hidden"}, "read_at": list(READ_AT), **index})
    write_text_atomic(files["names"], table.to_csv(index=False))
    return files


def load_states(run_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """The names table and the tensors of a run folder (``save_states``); ValueError when a file is missing or the
    tensors' index is not the table's rows (the files do not belong together). A table of the GPU part of 2026-10-21
    (commit 57634c2) has no ``panel_kind``: its ``kind`` is the panel's, so it is copied there (labels.relabel reads it)."""
    files = states_files(run_dir)
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise ValueError(f"E6 states missing: {', '.join(missing)}")
    table = pd.read_csv(files["names"], dtype={"paper_id": str, "citation_bin": str, "before_token": str, "first_token": str},
                        keep_default_na=False, na_values=[])
    if PANEL_KIND not in table.columns:
        table.insert(table.columns.get_loc("kind") + 1, PANEL_KIND, table["kind"])
    tensors = {**torch.load(files["readouts"]), **torch.load(files["hidden"])}
    for key, column in zip(INDEX_KEYS, ("paper_id", "name_index")):
        if list(tensors.get(key, [])) != table[column].tolist():
            raise ValueError(f"{files['names'].name} and the tensors of {run_dir} disagree on {column}: not the same run")
    if list(tensors.get("read_at", [])) != list(READ_AT):
        raise ValueError(f"the tensors of {run_dir} were read at {tensors.get('read_at')}, not {READ_AT}")
    return table, tensors
