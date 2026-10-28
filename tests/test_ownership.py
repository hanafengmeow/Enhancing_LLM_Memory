"""Names and rules defined once (.claude/rules/code.md: "Names of modes, files, columns and shared rules are defined
once, in the module that owns them"): each pattern below may match only in its owner's file under src/elm/, so a
second copy of a shared rule fails here instead of drifting (the whole-codebase audit of 2026-10-14 found the
margin formula, the paper selection and the team draw written two or three times). An empty owner set retires a
name: it lives in base.yaml now, or its copy was removed."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_data          # checks the project as it is (the code); writes nothing

SRC = Path(__file__).resolve().parents[1] / "src" / "elm"


# ── names owned once ─────────────────────────────────────────────────────────

# A definition that lives in ONE module (code.md: names of modes, files and columns are defined once): the
# regular expression of its line (under src/elm/, vendor left out) -> the files allowed to hold it, relative to
# src/elm/ (an empty set: a retired copy that must not come back; the owner is named in the comment).
OWNED_ONCE = {
    r"^SIGNS\s*=": {"stages/steer/results.py"},
    r"^PLUS, MINUS\s*=": {"stages/steer/results.py"},
    r"^N_FALSE\s*=": {"authorship/distractors/real_team.py"},
    r"^LETTERS\d?\s*=\s*[\"(]": {"authorship/questions/mc4.py", "authorship/questions/mc2.py"},
    r"^PANEL_METRICS\s*=": {"authorship/metrics/panel.py"},
    r"\"info\", \"truth\", \"truth_x_info\"": {"authorship/metrics/panel.py"},     # the metric list of the answers (PANEL_METRICS)
    r"^STRONG_OUTCOME\s*=": set(),            # label/results.py STRONG
    r"^DEFAULT_RULES\s*=": set(),             # base.yaml -> label, read by label/rules.load_rules
    r"^(TARGET|OTHER)_FRACTIONS\s*=": set(),  # base.yaml -> split.fractions / other_fractions
    # The group names (user, 2026-10-18: recalled / known / unknown / notsure) and the one mapping of the old names
    # (guard / target / control / excluded) that every loader of a finished run reads through.
    r"^(GROUPS|OLD_GROUP_NAMES)\s*=": {"stages/label/results.py"},
    r'"(guard|excluded|recalled|notsure)"': {"stages/label/results.py"},
    r"^(MC_KIND_\w+|KIND(_B)?)\s*=\s*\"": {"stages/prepare/team_items.py"},   # the kind names: prepare owns them
    r"^\w*CANDIDATES\s*=\s*\d": {"stages/prepare/team_items.py"},           # the 19 false candidate lists
    r"^OWN_FIRST_NAME\s*=": set(),           # the filter column: filter/results.load_own_first_names reads it
    r'\["prepare"\]\["bins"\] if b in': {"authorship/papers.py"},   # the bin order of every per-bin table: bins_in_order
    # Added after the whole-codebase audit of 2026-10-14 (each rule had been written two or three times):
    r"^(LIST_CAP|OWN_NAME_MAX_WORDS|SEPARATOR|ET_AL)\s*=": {"authorship/names.py"},          # the shown-list format
    r"^def (author_keys|author_key|shown_key)\(": {"authorship/names.py"},                  # one author identity
    r"\[initial_surname\(\w+\) for": {"authorship/names.py"},                             # names.initial_surnames
    r"^(REUSE_CAP|WINDOWS|ANY_BIN)\s*=": {"authorship/distractors/real_team.py"},           # the team rule's settings
    r"^def (draw_order|paper_rng|draw_all)\b": {"authorship/distractors/real_team.py"},     # one team draw
    r"\{REAL_TEAM\}": set(),                       # the per-paper seed text: real_team.paper_rng, never the registry name
    r"^N_CANDIDATES\s*=": {"stages/prepare/team_items.py"},
    r"^PAPERS_FILE\s*=": {"authorship/papers.py"},                                          # papers_9108.csv
    r"^def (margins|false_means)\(": {"authorship/metrics/margins.py"},                     # the margin formula
    r"^MARGIN_KEYS\s*=": {"authorship/metrics/margins.py"},
    r"^def candidate_texts\(": {"stages/gap/results.py"},                                  # the candidate texts
    r"^def papers_of\(": {"stages/split/results.py"},                                      # the paper selection
    r"\bnat\w*\[L\]\s*/\s*typical\w*\[L\]": {"stages/vectors/results.py"},                  # natural / typical, steer's unit (relative_norms)
    r"^def (select_papers|papers_in_groups|iter_shard|load_split_sha256|names_per_candidate)\(": set(),   # retired copies
    r"^(PARTS)\s*=": {"stages/split/results.py"},
    r"^(SPLITS|N_FALSE_CANDIDATES|CI_LEVEL|DEFAULT_RULE|DEFAULT_KEEP|WMEAN_TAUS|MIN_EFFECTIVE_SHARE|N_TOP_BINS|"
    r"DEFAULT_NEGATIVES|RERUN_MAX_NEW_TOKENS|LEGACY_MODES)\s*=": set(),       # retired: their values live in base.yaml
    r"^SECOND_DRAW_INPUTS\s*=": {"stages/label/second_draw.py"},
    r"\"(knows_but_cant_say|knows_and_says|does_not_know|not_measured)\"": {"stages/filter/results.py"},   # old groups
    r"^IDENTITY_KEYS\s*=": {"llm/loading.py"},                                             # the model identity
    r"^S[23]_METRIC\s*=": {"stages/evaluate/proxy.py"},
    r"any_true_first": set(),                         # the panel's first_is_any_true is the one name
    r"^(POSITION_SHORT|RANDOM|CONTROL_KINDS|METRICS)\s*=": {"stages/steer/results.py"},
    r"^def (rank_among_controls|own_controls)\(": {"stages/steer/results.py"},
    r"^SHUFFLED_AGGREGATION\s*=": {"stages/vectors/results.py"},
    r"^def split_sha256_of\(": {"common/upstream.py"},
    r"^def (load_prereg|prereg_path|setting_id_of)\(": {"common/prereg.py"},          # read by steer and evaluate
    r'endswith\(b"\\n"\)': {"common/files.py"},                                          # the torn-tail reader
    r"json\.dumps\(nan_to_none\(": {"common/files.py"},                                    # files.jsonl_line
    r'"(started|partial|complete)"': {"common/runs.py"},                                     # runs.STARTED / PARTIAL / COMPLETE
    # The analysis stage (2026-10-15): the names behind the panel's counts, the label rules for a reader that writes no
    # label run, the entry ids, and the finish reasons.
    r"^def answer_matches\(": {"authorship/metrics/panel.py"},
    r"^\s+def match_pairs\(": {"authorship/metrics/recall.py"},
    r"^def (recall_levels|label_papers|pass_agreement)\(": {"stages/label/results.py"},
    r"^ENTRIES\s*=": {"stages/analysis/results.py"},
    r'^\w*REASONS?\s*=\s*\(?"(stop|length)"': {"llm/generation.py", "authorship/metrics/panel.py"},   # FINISH_REASONS, CUT_OFF_REASON
    # Job snapshots (2026-10-15): data is found by config.data_root() alone ($ELM_DATA_ROOT in a cluster job); ROOT
    # joins only code read from the project (config/, experiment files, prereg.md, the code's git) and the laptop's .env.
    r"ELM_DATA_ROOT": {"common/config.py"},
    # Shards (2026-10-15): the shard suffix of a run folder, the K/N parsing, the paper share and the merge live in
    # common/shards.py; a stage names its shard through shard_tag / take_shard / shard_card and merges through merge_shards.
    r"\.shard\{|\\\.shard\(|^def (parse_shard|shard_tag|take_shard|shard_card|shard_of_card|plain_name)\(": {"common/shards.py"},
    r"^def (merge_shards|write_merged|check_file)\(": {"common/shard_merge.py"},   # the merge of shard folders (2026-10-18)
    # The structure review of 2026-10-21 (each written twice or more; code.md "Reuse"):
    r"render_chat\([\w.]+, open_messages\(|^def open_prompt\(": {"stages/filter/results.py"},   # the open-question prompt
    r"is a complete run with other settings|^def finished_with_settings\(": {"common/runs.py"},   # the same command again
    r"^def (pid_alive|process_alive)\(": {"common/claims.py"},                          # is a pid alive on this host
    r"^def (average_ranks|resamples|quantile_interval|two_sided)\(": {"authorship/metrics/nonparametric.py"},
    r"np\.(quantile|percentile)\(|rng\.integers\(0, \w+, size=\(": {"authorship/metrics/nonparametric.py"},  # the bootstrap
    r"^def _num\(\w+\)|^def float_or_nan\(": {"common/files.py"},                       # a stored value read as a float
    r"torch\.save\(": {"common/files.py"},                                              # files.save_tensor_atomic
    r"^def check_shards\(|shard_of_card\(card\) != \(k, n\)": {"common/shard_merge.py"},   # the shard-card checks
    # The margins' inputs from the lists by index (margins.split_candidate_logps); the gap report reads whole rows its
    # own way (n_lists counts every list), kept so the gap run's bin table rebuilds the same.
    r"i > (TRUE_CANDIDATE|true_index)": {"authorship/metrics/margins.py", "stages/gap/report.py"},
    r"\bROOT\s*/": {"common/config.py", "common/runs.py", "common/provenance.py", "common/prereg.py",
                    "llm/openrouter.py", "stages/prepare/fetch/collaborators_s2.py"},
}


def test_names_are_defined_once():
    bad = []
    for pattern, owners in OWNED_ONCE.items():
        rx = re.compile(pattern, re.M)
        for f in sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts):
            rel = f.relative_to(SRC).as_posix()
            if not rel.startswith("vendor/") and rx.search(f.read_text(encoding="utf-8")) and rel not in owners:
                bad.append(f"src/elm/{rel} defines {pattern!r}; owner: {', '.join(sorted(owners)) or 'none (retired)'}")
    assert not bad, "import the owner's name instead:\n" + "\n".join(bad)
