"""Step 0 (prepare, laptop, CPU): choose the candidate papers and build their multiple-choice questions.

Entry points, one per script in scripts/prepare/:

* ``build_questions``              papers_9108.csv + mc_<mode>.jsonl for random_field, same_field_swap, no_title
* ``fetch_collaborators``          co-authors of every first author from Semantic Scholar (network, resumable)
* ``build_collaborator_questions`` mc_collaborator_swap.jsonl from the fetched co-authors
* ``build_team_questions``         plan v3: mc_team.jsonl, candidates.jsonl, mc_team_b.jsonl (team_items.py)
* ``build_coauthor_questions``     plan v3: mc_coauthor.jsonl from coauthors.jsonl (coauthor_items.py)

The two plan-v3 builders take ``rebuild_check`` (the refactor check of done.md, ``check_rebuild``): the
files are built into a temporary folder and compared by sha256 with the files of data/prepared/ (or of
``out_dir``), which are not touched; a file that differs ends the script with exit code 1.

The sixth script, scripts/prepare/fetch_coauthors.py (co-authors WITHOUT an API key: coauthors_cache/
and coauthors.jsonl), calls ``authorship.distractors.coauthors_s2.run`` directly instead of a function
here, so that it runs on a machine with only ``requests`` (this module needs pandas and pyyaml).

Everything is written to data/prepared/. Running them again gives the same files.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ...authorship.distractors import COLLABORATOR_SWAP
from ...authorship.distractors.collaborator_swap import MIN_COLLABORATORS
from ...authorship.distractors.collaborators import (
    collaborators_cache_dir, first_authors, load_s2_key, make_collaborator_index,
)
from ...authorship.papers import (
    load_candidate_papers, load_eval_sample, select_candidates, write_candidates, write_mc_file,
)
from ...authorship.questions.mc4 import LETTERS4
from ...common.config import check_keys, load_config, prepared_dir
from ...common.files import sha256_file, spaced_indexes, write_jsonl, write_text_atomic
from ...common.provenance import git_info
from ...common.runs import today
from . import coauthor_items, team_items
from .items import build_collaborator_items, build_mc_items
from .results import BUILD_CARD_FILE, coauthors_file, load_build_card, load_coauthors, papers_file


def build_questions() -> list[Path]:
    """Choose the papers (base.yaml -> prepare) and build the MC items that need no outside data."""
    cfg = load_config()
    bins, per_bin, modes = cfg["prepare"]["bins"], cfg["prepare"]["per_bin"], cfg["prepare"]["mc_modes"]
    seed = int(cfg["seed"])

    papers = load_eval_sample()
    print(f"loaded {len(papers)} papers from the evaluation sample")

    chosen = select_candidates(papers, bins, per_bin, seed)
    print(f"\nchosen: {len(chosen)} papers ({len(bins)} bins, per bin: {per_bin})")
    counts = Counter(p["citation_bin"] for p in chosen)
    for b in bins:
        print(f"  {b:>10}: {counts[b]}")

    items = build_mc_items(papers, chosen, modes, seed=seed)
    written = write_candidates(chosen, items)

    for mode, records in items.items():
        letters = Counter(r["correct_label"] for r in records)
        print(f"\nmode {mode}: {len(records)} items, fallbacks: 0 (build_mc_items raises on any)")
        print("  correct letter:", {L: letters[L] for L in LETTERS4})
        ex = records[0]
        print(f"  example: '{ex['title']}' ({ex['year']}), {ex['field']}, {ex['citations']} citations")
        for L, opt in zip(LETTERS4, ex["options"]):
            mark = " <-- correct" if L == ex["correct_label"] else ""
            print(f"    {L}: {', '.join(opt)}{mark}")

    if COLLABORATOR_SWAP in modes:
        print(f"\nmode {COLLABORATOR_SWAP}: not built here (needs Semantic Scholar data). Run\n"
              "  scripts/prepare/fetch_collaborators.py   then   scripts/prepare/build_collaborator_questions.py")

    print("\nwritten:")
    for p in written:
        print(f"  {p}")
    return written


def fetch_collaborators(limit: int | None = None, interval: float | None = None,
                        max_fail_streak: int = 15) -> None:
    """Fetch the co-authors of every first author (resumable; failed authors are tried again next time)."""
    has_key = load_s2_key()
    interval = interval if interval is not None else (1.1 if has_key else 3.0)
    names = first_authors(load_candidate_papers(limit))
    index = make_collaborator_index(min_interval=interval)

    todo = [n for n in names if index.cached(n) is None]
    print(f"first authors: {len(names)} | already cached: {len(names) - len(todo)} | to fetch: {len(todo)}")
    print(f"API key: {'yes' if has_key else 'NO (slow, many refusals)'} | seconds between calls: {interval} "
          f"| cache: {collaborators_cache_dir()}")

    t0 = time.time()
    n_ok = n_fail = streak = 0
    for i, name in enumerate(todo, 1):
        result = index.fetch_checked(name)
        if result is None:
            n_fail += 1
            streak += 1
            if streak >= max_fail_streak:
                print(f"stopping: {streak} authors in a row failed. Wait a while (or add an API key) "
                      "and run the same command again; nothing is lost.")
                break
        else:
            n_ok += 1
            streak = 0
        if i % 100 == 0 or i == len(todo):
            rate = (time.time() - t0) / i
            print(f"  {i}/{len(todo)} authors | fetched {n_ok} | failed {n_fail} | "
                  f"{rate:.1f} s per author | about {rate * (len(todo) - i) / 3600:.1f} h left", flush=True)

    cached = {n: index.cached(n) for n in names}
    done = {n: c for n, c in cached.items() if c is not None}
    enough = sum(1 for c in done.values() if len(c) >= MIN_COLLABORATORS)
    print(f"\ncached authors: {len(done)} of {len(names)} ({100 * len(done) / max(len(names), 1):.1f}%)")
    if done:
        print(f"coverage: {enough} of {len(done)} cached authors have >= {MIN_COLLABORATORS} collaborators "
              f"({100 * enough / len(done):.1f}%)  [the old team's paper reports 96.7%]")
    print("next: .venv/bin/python scripts/prepare/build_collaborator_questions.py")


def build_collaborator_questions() -> Path | None:
    """Build mc_collaborator_swap.jsonl for every paper whose first author is in the cache."""
    seed = int(load_config()["seed"])
    chosen = load_candidate_papers()
    index = make_collaborator_index()
    names = first_authors(chosen)
    collaborators = {n: c for n in names if (c := index.cached(n)) is not None}
    print(f"first authors with fetched co-authors: {len(collaborators)} of {len(names)}")
    if not collaborators:
        print("nothing to build: run scripts/prepare/fetch_collaborators.py first")
        return None

    records = build_collaborator_items(load_eval_sample(), chosen, collaborators, seed=seed)
    out = write_mc_file(COLLABORATOR_SWAP, records)

    n_fb = sum(r["fell_back"] for r in records)
    letters = Counter(r["correct_label"] for r in records)
    print(f"items: {len(records)} of {len(chosen)} papers "
          f"({len(chosen) - len(records)} papers wait for their first author to be fetched)")
    print(f"fell back to same_field_swap (fewer than 3 usable co-authors): {n_fb} "
          f"({100 * n_fb / len(records):.1f}%)")
    print("correct letter:", {L: letters[L] for L in LETTERS4})
    ex = next((r for r in records if not r["fell_back"]), records[0])
    print(f"example: '{ex['title']}' ({ex['year']})")
    for L, opt in zip(LETTERS4, ex["options"]):
        print(f"    {L}: {', '.join(opt)}{' <-- correct' if L == ex['correct_label'] else ''}")
    print("written:", out)
    return out


# ── plan v3: the team and coauthor items ─────────────────────────────────────

# What each plan-v3 builder writes into data/prepared/ (the files its rebuild check compares; the build card
# BUILD_CARD_FILE records them, one section per builder, keyed by the kind).
TEAM_FILES = (team_items.MC_TEAM_FILE, team_items.CANDIDATES_FILE, team_items.MC_TEAM_B_FILE)
COAUTHOR_FILES = (coauthor_items.MC_COAUTHOR_FILE,)
# The keys of base.yaml's prepare section (config.check_keys refuses any other: a misspelt ``second_draw`` would
# otherwise leave mc_team_b.jsonl out without a word).
PREPARE_KEYS = ("bins", "per_bin", "mc_modes", "second_draw", "list_cap", "team", "candidates")


def build_team_questions(limit: int | None = None, out_dir: str | Path | None = None,
                         rebuild_check: bool = False) -> list[Path] | dict[str, bool]:
    """The entry point of scripts/prepare/build_team_items.py: mc_team.jsonl and candidates.jsonl for every
    paper of papers_9108.csv (or ``limit`` papers evenly spaced through it; the pool of sources stays
    complete) and mc_team_b.jsonl for the second draw's sample of them (base.yaml -> prepare.second_draw),
    written to data/prepared/ or ``out_dir`` with their section of the build card, and a printed report.
    Returns the files written. With ``rebuild_check`` nothing is written there: ``check_rebuild`` builds the
    same files in a temporary folder and compares them with those in data/prepared/ (or ``out_dir``)."""
    if rebuild_check:
        return check_rebuild(lambda folder: _write_team_items(limit, folder), TEAM_FILES, team_items.KIND, out_dir)
    return _write_team_items(limit, out_dir)


def build_coauthor_questions(limit: int | None = None, out_dir: str | Path | None = None,
                             rebuild_check: bool = False) -> list[Path] | dict[str, bool]:
    """The entry point of scripts/prepare/build_coauthor_items.py: mc_coauthor.jsonl for every paper of
    papers_9108.csv (or ``limit`` papers evenly spaced through it), written to data/prepared/ or ``out_dir``
    with its section of the build card, and a printed report. Needs data/prepared/coauthors.jsonl (in git as
    coauthors.jsonl.gz: ``gunzip -k`` it first). Returns the files written; ``rebuild_check`` as in
    ``build_team_questions``."""
    if rebuild_check:
        return check_rebuild(lambda folder: _write_coauthor_items(limit, folder), COAUTHOR_FILES,
                             coauthor_items.KIND, out_dir)
    return _write_coauthor_items(limit, out_dir)


def check_rebuild(build: Callable[[Path], list[Path]], files: tuple[str, ...], section: str,
                  reference: str | Path | None = None) -> dict[str, bool]:
    """The refactor check of done.md for prepared files: ``build(folder)`` writes its files into a temporary
    folder, and each of ``files`` is compared by sha256 with the file of the same name in ``reference``
    (default data/prepared/), which is not touched; a file missing on either side counts as different. The
    build card there (its ``section``) is checked too: it must record the sha256 of the kept files (a card
    that is missing is reported, not refused). Prints one line per file; returns ``{file: identical}``.
    When a file differs, or the card records other files, it raises SystemExit naming them, so the script
    ends with exit code 1."""
    reference = Path(reference) if reference else prepared_dir()
    with tempfile.TemporaryDirectory(prefix="elm_prepare_rebuild_") as tmp:
        build(Path(tmp))
        print(f"\nrebuild check against {reference} (nothing there is written):")
        same, kept = {}, {}
        for name in files:
            new, old = Path(tmp) / name, reference / name
            new_sha = sha256_file(new) if new.exists() else None
            kept[name] = sha256_file(old) if old.exists() else None
            same[name] = new_sha is not None and new_sha == kept[name]
            print(f"  {name}: {'byte-identical' if same[name] else 'DIFFERENT'} "
                  f"(rebuilt {new_sha[:12] if new_sha else 'not written'}, kept {(kept[name] or 'missing')[:12]})")
    recorded = (load_build_card(reference).get(section) or {}).get("outputs")
    stale = [n for n in files if recorded is not None and (recorded.get(n) or {}).get("sha256") != kept[n]]
    print(f"  build card {BUILD_CARD_FILE} ({section}): " + ("missing" if recorded is None else
          f"DOES NOT DESCRIBE {', '.join(stale)}" if stale else "records the sha256 of every kept file"))
    bad = [name for name, ok in same.items() if not ok] + [f"the build card's {n}" for n in stale]
    if bad:
        raise SystemExit(f"rebuild check failed: {', '.join(bad)} differ from {reference}")
    return same


def prepare_settings() -> dict:
    """base.yaml's prepare section, its keys checked (PREPARE_KEYS; the nested ``second_draw`` too)."""
    prepare = check_keys(load_config()["prepare"], PREPARE_KEYS, "config/base.yaml prepare")
    check_keys(prepare.get("second_draw"), team_items.SECOND_DRAW_KEYS, "config/base.yaml prepare.second_draw")
    return prepare


def write_build_card(out_dir: Path, section: str, settings: dict, inputs: list[Path], outputs: list[Path],
                     limit: int | None) -> Path:
    """Record in ``out_dir``/team_items_card.json how one builder made its files, under ``section`` (the kind:
    ``team`` or ``coauthor``; the other builder's section is kept): the date, ``limit`` (null = every paper),
    the settings (``team_items.card_settings``, ``coauthor_items.card_settings``), the sha256 of the inputs,
    the sha256 and the number of lines of every file written, and the code's git commit
    (common/provenance.git_info; uncommitted code changes are named in ``code_warning``). Written after the
    files, so it describes them."""
    card = load_build_card(out_dir)
    card[section] = {"built": today(), "limit": limit, "settings": settings,
                     "inputs": {p.name: sha256_file(p) for p in inputs},
                     "outputs": {p.name: {"sha256": sha256_file(p), "n_lines": p.read_bytes().count(b"\n")}
                                 for p in outputs},
                     **git_info()}
    write_text_atomic(out_dir / BUILD_CARD_FILE, json.dumps(card, indent=2, ensure_ascii=False) + "\n")
    return out_dir / BUILD_CARD_FILE


def _write_team_items(limit: int | None, out_dir: str | Path | None) -> list[Path]:
    """Build and write the team items, the candidates and the second draw, then the card (``build_team_questions``)."""
    prepare = prepare_settings()
    bins, seed = prepare["bins"], int(load_config()["seed"])
    papers = load_candidate_papers()
    chosen = [papers[i] for i in spaced_indexes(len(papers), limit)]
    items, candidates, skipped = team_items.build_team_items(papers, chosen, bins, seed)
    out_dir = Path(out_dir) if out_dir else prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [write_jsonl(out_dir / team_items.MC_TEAM_FILE, items),
               write_jsonl(out_dir / team_items.CANDIDATES_FILE, candidates)]
    team_items.print_report(items, candidates, skipped, len(chosen))
    second = prepare.get("second_draw")
    if second:
        first_draw = {it["paper_id"]: it for it in items}
        sample = team_items.second_draw_sample([p for p in chosen if p["paper_id"] in first_draw], bins,
                                               int(second["n_papers"]), int(second["seed"]))
        items_b, skipped_b = team_items.build_team_b_items(papers, sample, first_draw, bins, int(second["seed"]))
        written.append(write_jsonl(out_dir / team_items.MC_TEAM_B_FILE, items_b))
        team_items.print_report_b(items_b, skipped_b, sample, bins, second)
    card = write_build_card(out_dir, team_items.KIND, team_items.card_settings(prepare, seed), [papers_file()],
                            written, limit)
    print("written:")
    for p in [*written, card]:
        print(f"  {p}")
    return written


def _write_coauthor_items(limit: int | None, out_dir: str | Path | None) -> list[Path]:
    """Build and write the coauthor items, then the card (``build_coauthor_questions``)."""
    if not coauthors_file().exists():
        raise FileNotFoundError(f"{coauthors_file()} is missing: unpack it first (gunzip -k {coauthors_file()}.gz)")
    prepare_settings()
    seed = int(load_config()["seed"])
    papers = load_candidate_papers()
    chosen = [papers[i] for i in spaced_indexes(len(papers), limit)]
    items, skipped = coauthor_items.build_coauthor_items(chosen, load_coauthors(), seed)
    out_dir = Path(out_dir) if out_dir else prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = write_jsonl(out_dir / coauthor_items.MC_COAUTHOR_FILE, items)
    coauthor_items.print_report(items, skipped, chosen)
    card = write_build_card(out_dir, coauthor_items.KIND, coauthor_items.card_settings(seed),
                            [papers_file(), coauthors_file()], [path], limit)
    print(f"written:\n  {path}\n  {card}")
    return [path]
