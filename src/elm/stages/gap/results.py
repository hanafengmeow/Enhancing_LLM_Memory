"""What a gap run (Step 1.5) leaves for the later stages: its file names, their columns, the loader of
candidate_logp.jsonl (the unsteered log p of every candidate list of every paper, read by the label stage),
and the candidate texts themselves, written the same way by every stage that scores them."""

from __future__ import annotations

from pathlib import Path

from ...authorship.names import first_name_text, format_list, scored_names
from ...common.files import read_jsonl
from ...common.runs import resolve_run

STAGE = "gap"

BINS_FILE = "bin_table.csv"
CANDIDATE_LOGP_FILE = "candidate_logp.jsonl"   # one row per paper and candidate
CANDIDATES_MODE = "candidates"             # settings.mode of a gap run (plan v3: the candidate lists of candidates.jsonl)

# The candidate rows (plan_v3_code.md section 3; read by stages/label/).
LIST_KIND = "list"                         # a candidate list: index 0 the true list, 1-19 real teams, -1 the own first name
AUTHOR_FIRST_KIND = "author_first"         # one true author alone as the first name; index = its position in the true list
TRUE_CANDIDATE = 0
OWN_FIRST_CANDIDATE = -1


def candidate_texts(row: dict, own_first_name: str | None) -> list[tuple[str, int, str, int]]:
    """``(kind, candidate_index, text, n_scored)`` of every candidate of one paper, the texts whose log p a
    gap run stores (the one owner: the gap stage scores them unsteered, the steer stage under every setting,
    the speed test times them): the lists in stored
    order (the shared format, at most LIST_CAP names then "et al."; ``n_scored`` = the names that get a
    span, ``names.scored_names``), the model's own first name (index -1) when it wrote one, then each
    true author alone (kind ``author_first``, index = its position); the single names end with ";" when
    the true list has more than one name (``names.first_name_text``, which also caps a name's words)."""
    lists = row["lists"]
    true = lists[TRUE_CANDIDATE]
    out = [(LIST_KIND, i, format_list(names), len(scored_names(names))) for i, names in enumerate(lists)]
    if own_first_name:
        out.append((LIST_KIND, OWN_FIRST_CANDIDATE, first_name_text(own_first_name, true), 1))
    out += [(AUTHOR_FIRST_KIND, j, first_name_text(format_list(names), true), 1)
            for j, names in enumerate(row.get("author_first") or [])]
    return out


CANDIDATE_KEYS = ("paper_id", "kind", "candidate_index", "text", "n_names", "truncated", "token_ids", "per_token_logp",
                  "token_offsets", "per_name_logp", "fallback_join")
BIN_COLUMNS = ("bin", "n", "n_lists", "true_pos1_logp", "false_pos1_logp", "true_all_logp", "false_all_logp",
               "true_best_%", "own_pos1_logp", "n_fallback")
# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {CANDIDATE_LOGP_FILE: CANDIDATE_KEYS, BINS_FILE: BIN_COLUMNS}


def load_candidate_logp(run: str | Path) -> dict[str, list[dict]]:
    """``{paper_id: [candidate rows]}`` of a gap run's candidate_logp.jsonl (CANDIDATE_KEYS), the rows of a
    paper in file order: the lists (kind ``list``, index 0 the true list, 1-19 the real teams, -1 the own
    first name), then the ``author_first`` rows."""
    out: dict[str, list[dict]] = {}
    for r in read_jsonl(resolve_run(run) / CANDIDATE_LOGP_FILE):
        out.setdefault(r["paper_id"], []).append(r)
    return out
