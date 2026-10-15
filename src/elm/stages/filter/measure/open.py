"""The open question of the measure path (plan v3 step 1): greedy answers in left-padded batches, one JSON line
per paper with the metric panel (``answer_open``, ``open_row``), and the noise re-run (``rerun_open``): some papers
answered again at another batch size, each row saying whether the text ``changed`` (the batch an answer came from
is the only thing that changes, so a changed text is batching noise). The papers of the re-run are
``noise_papers``: ``noise_rerun`` papers evenly spaced through the WHOLE paper list (common/files.spaced_indexes),
restricted to the papers this run answers, so shard K of N re-answers its share of the same papers an unsharded
run would pick (common/shards.py). A stopped run continues where it was (a torn last line is dropped and redone).
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from ....authorship.metrics.panel import panel
from ....authorship.names import cap_words, initial_surname
from ....authorship.questions.open import open_messages
from ....common.files import jsonl_line, read_jsonl, read_jsonl_resume, spaced_indexes
from ....llm.chat import render_chat
from ....llm.generation import generate_batch
from ..results import NOISE_FILE, OPEN_FILE


def answer_open(model, tokenizer, path: Path, papers: list[dict], batch_size: int, max_new_tokens: int,
                resume: bool = True, first: dict[str, str] | None = None) -> int:
    """Greedy answers for the papers not yet in ``path``, ``batch_size`` prompts per left-padded batch,
    one line per paper after each batch. ``batch_id`` numbers the batches of the file (continued on a
    resume). With ``first`` (the main file's answers, noise re-run) each row also says whether the
    text ``changed``. Returns the number of papers answered now."""
    done = read_jsonl_resume(path) if resume else []
    have = {r["paper_id"] for r in done}
    todo = [p for p in papers if p["paper_id"] not in have]
    batch_id = max((int(r["batch_id"]) for r in done), default=-1) + 1
    print(f"[filter] {path.name}: {len(todo)} papers to answer ({len(have)} done)")
    with open(path, "a", encoding="utf-8") as f:
        for b in tqdm(range(0, len(todo), batch_size), desc=f"open answers ({path.name})", unit="batch"):
            part = todo[b:b + batch_size]
            prompts = [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in part]
            answers = generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size=batch_size)
            for p, g in zip(part, answers):
                row = open_row(p, g, batch_id)
                if first is not None:
                    row["changed"] = int(g.text != first.get(p["paper_id"]))
                f.write(jsonl_line(row))
            f.flush()
            batch_id += 1
    return len(todo)


def open_row(paper: dict, answer, batch_id: int) -> dict:
    """One line of open_results.jsonl (MEASURE_OPEN_KEYS): the answer, how it stopped, the metric panel,
    and the first name the model wrote in the shared format (None when it wrote no name; the first parsed
    name is cut to OWN_NAME_MAX_WORDS words first, ``names.cap_words``, so a sentence written before the
    first ";" cannot become a long "name")."""
    s = panel(paper["authors"], answer.text, answer.finish_reason)
    names = s["names"]
    return {"paper_id": paper["paper_id"], "generated_text": answer.text, "finish_reason": answer.finish_reason,
            "n_tokens": answer.n_tokens, "parse_class": s["parse_class"], "names": names,
            "m": s["m"], "h": s["h"], "u": s["u"], "hr2": s["hr2"], "fa1": s["fa1"],
            "first_is_any_true": s["first_is_any_true"], "exact": s["exact"], "n_names": s["n_names"],
            "own_first_name": initial_surname(cap_words(names[0])) if names else None, "batch_id": batch_id}


def noise_papers(all_papers: list[dict], papers: list[dict], n: int) -> list[dict]:
    """The papers of the noise re-run: ``n`` evenly spaced through ``all_papers`` (the whole list the run
    draws from), kept in that order and restricted to ``papers`` (the papers this run answers: a shard's
    share, or all of them)."""
    chosen = {all_papers[i]["paper_id"] for i in spaced_indexes(len(all_papers), n)} if n else set()
    return [p for p in papers if p["paper_id"] in chosen]


def rerun_open(model, tokenizer, out_dir: Path, chosen: list[dict], batch_size: int, max_new_tokens: int,
               resume: bool = True) -> int:
    """The noise re-run: the ``chosen`` papers (``noise_papers``) answered again at ``batch_size`` into
    open_results_noise.jsonl, each row with ``changed`` against the main file's answer."""
    first = {r["paper_id"]: r["generated_text"] for r in read_jsonl(out_dir / OPEN_FILE)}
    missing = [p["paper_id"] for p in chosen if p["paper_id"] not in first]
    if missing:
        raise RuntimeError(f"noise re-run: {len(missing)} papers have no first answer in {OPEN_FILE} (run the open question first)")
    return answer_open(model, tokenizer, out_dir / NOISE_FILE, chosen, batch_size, max_new_tokens, resume, first=first)
