"""Study routes, the GPU step (experimental/src/experimental/routes/README.md):

    python experimental/scripts/routes/run.py [--exp routes.yaml] [--limit N] [--tag T]

For each cohort paper: the three answer-free pools (ordinary samples, forced starts, self-generated cues), the forward
score of every distinct answer and of the greedy answer, one choice question per pool; then the gold-supplied
diagnostic (gold against greedy, both orders; gold, greedy and the model's own top lists, rotated; every question's
base option order is seeded random). The method arms see only the gold-free view of a paper. With --pools-from the
starts and cues pools are taken from an earlier complete run (generation settings and papers checked), and only the
ordinary pool, the scores, the choices and the diagnostic are computed. Writes data/runs/routes/<date>_<model>_<tag>/: candidates.jsonl.gz,
answers.jsonl.gz, choices.jsonl.gz, judge.jsonl.gz, run.json. No answer is scored against the true authors here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shared_core.common.config import check_keys, model_spec, path, use_experiment
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, read_jsonl, stored_path, write_jsonl
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, is_finished, new_run_dir, read_run_card, resolve_run, run_ref,
                                     write_run_card)

from experimental.routes import arms
from experimental.routes.choice import answer_key, choose, option_names
from experimental.routes.cohort import method_view
from experimental.routes.generate import Sampling
from experimental.routes.selectors import choice_items, distinct, forward_scores

from shared_core.authorship.names import initial_surnames, shown_names

EXPERIMENT, STUDY = "experimental", "routes"
RUN_KEYS = ("model", "papers", "n_ordinary", "n_starts", "n_cues", "max_new_tokens", "cue_tokens", "cue_request",
            "temperature", "top_p", "top_k", "seed", "choice_template", "choice_orders", "choice_max_options",
            "diag_orders", "diag_alternatives", "batch_size", "prefix_ks", "choice_ks")
READ_KEYS = ("donor_papers", "n_donors")
BASE_ARMS = ("ordinary", "starts", "cues")
FOLDER = Path(__file__).resolve().parents[2]


def read_config(exp: str) -> tuple[Path, dict]:
    exp_file = Path(exp) if Path(exp).exists() else FOLDER / "config" / exp
    keys = (*RUN_KEYS, *READ_KEYS, "tag")
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), keys, str(exp_file))
    if any(k not in cfg for k in keys):
        raise RunConfigError(f"{exp_file} lacks {[k for k in keys if k not in cfg]}")
    return exp_file, cfg


GENERATED = ("starts", "cues")                     # the arms whose pools a later run may take over (--pools-from)
GEN_KEYS = ("model", "n_starts", "n_cues", "max_new_tokens", "cue_tokens", "cue_request", "temperature", "top_p", "top_k", "seed")


QUESTION_KEYS = ("title", "year", "question")         # what a reused pool's papers must share with this cohort


def check_reuse(ref: str, cfg: dict, papers: list[dict]) -> tuple[Path, list[dict]]:
    """The source run of --pools-from, checked before the model loads: complete, the same generation settings, and the
    same papers asking the same questions (its recorded cohort file is read back, its sha256 checked). Returns the run
    and the input entries to record (the source's candidate file, with its hash)."""
    src = resolve_run(ref)
    card = read_run_card(src)
    if not is_finished(src) or any(card["settings"].get(k) != cfg[k] for k in GEN_KEYS):
        raise RunConfigError(f"{ref} is not complete or was generated with other settings ({GEN_KEYS})")
    recorded = [e for e in card.get("inputs", []) if e["file"].endswith(".jsonl")]
    if len(recorded) != 1:
        raise RunConfigError(f"{ref}: its run card does not name one cohort file")
    cohort_file = path("data").parent.parent / recorded[0]["file"]
    if not cohort_file.exists() or file_entry(cohort_file)["sha256"] != recorded[0]["sha256"]:
        raise RunConfigError(f"{ref}: its cohort file {recorded[0]['file']} is missing here or changed since")
    theirs = {r["paper_id"]: r for r in read_jsonl(cohort_file)}
    for p in papers:
        q = theirs.get(p["paper_id"])
        if q is None or any(q[k] != p[k] for k in QUESTION_KEYS):
            raise RunConfigError(f"{ref}: paper {p['paper_id']} is missing there or asks another question")
    return src, [file_entry(stored_path(src / "candidates.jsonl"))]


def reused_pools(src: Path, cfg: dict, settings: dict, paper_ids: list[str]) -> dict[str, dict[str, dict]]:
    """The starts and cues pools of the checked source run (check_reuse), once the model is loaded: its model revision
    and chat template must be this run's too."""
    card = read_run_card(src)
    if any(card["settings"].get(k) != settings.get(k) for k in IDENTITY_KEYS):
        raise RunConfigError(f"{run_ref(src)} was generated by another model revision or chat template ({IDENTITY_KEYS})")
    got = {arm: {} for arm in GENERATED}
    for c in iter_jsonl_resume(src / "candidates.jsonl"):
        if c["arm"] in GENERATED:
            pool = got[c["arm"]].setdefault(c["paper_id"], {"overhead_tokens": c["overhead_tokens"], "candidates": []})
            pool["candidates"].append({k: v for k, v in c.items() if k not in ("paper_id", "candidate", "overhead_tokens")})
    for arm, n in (("starts", cfg["n_starts"]), ("cues", cfg["n_cues"])):
        if not n:
            continue
        if set(got[arm]) != set(paper_ids) or any(len(v["candidates"]) != n for v in got[arm].values()):
            raise RunConfigError(f"{run_ref(src)}: its {arm} pools do not cover these papers with {n} candidates each")
    return got


def pools(model, tokenizer, view: list[dict], cfg: dict, source: Path | None, settings: dict) -> dict[str, dict[str, dict]]:
    """{arm: {paper_id: {"overhead_tokens", "candidates"}}}; with ``pools_from`` the starts and cues pools are that
    run's, the ordinary pool is always this cohort's stored samples."""
    out = {"ordinary": arms.ordinary(tokenizer, view, cfg["n_ordinary"])}
    if source is not None:
        return {**out, **reused_pools(source, cfg, settings, [p["paper_id"] for p in view])}
    s = Sampling(cfg["temperature"], cfg["top_p"], cfg["top_k"])
    out["starts"] = arms.starts(model, tokenizer, view, cfg["n_starts"], cfg["max_new_tokens"], cfg["batch_size"])
    if cfg["n_cues"]:                                     # n_cues 0: no cue arm (the all-bins run of 2026-11-17)
        out["cues"] = arms.cues(model, tokenizer, view, cfg["n_cues"], cfg["cue_request"], cfg["cue_tokens"], s, cfg["seed"],
                                cfg["max_new_tokens"], cfg["batch_size"])
    return out


def prefix_pools(got: dict[str, dict[str, dict]], prefix_ks: list[int]) -> dict[str, dict[str, dict]]:
    """Each pool cut to its first k candidates for every k of prefix_ks (ordinary: the first k samples; starts: the k
    most likely starts), labelled "<arm>@<k>"; with one k the pools keep their own names (the 176-paper runs)."""
    out = {}
    for arm, by_paper in got.items():
        for k in prefix_ks:
            label = arm if len(prefix_ks) == 1 else f"{arm}@{k}"
            if any(len(v["candidates"]) < k for v in by_paper.values()):
                raise RunConfigError(f"the {arm} pool has fewer than {k} candidates for some paper")
            out[label] = {pid: {"overhead_tokens": v["overhead_tokens"], "candidates": v["candidates"][:k]}
                          for pid, v in by_paper.items()}
    return out


def diagnostic_items(paper: dict, n_alt: int) -> tuple[dict, dict] | None:
    """The 2-option and the 8-option diagnostic questions of a paper (options listed gold, greedy, own lists; the shown
    orders are seeded random, choice.orders_for), or None when the greedy answer names nobody."""
    gold = shown_names(initial_surnames(paper["gold"]["authors"]))
    greedy = option_names(paper["greedy_text"], paper["greedy_finish"])
    if not greedy:
        return None
    seen = {answer_key(paper["greedy_text"], paper["greedy_finish"]), tuple(answer_key("; ".join(paper["gold"]["authors"])))}
    own, labels = [], []
    for k, t in enumerate(paper["evaluation"]["own_top_lists"]):
        key = answer_key(t)
        if key and key not in seen and len(own) < n_alt:
            seen.add(key)
            own.append(option_names(t))
            labels.append(f"own_{k}")
    pid = paper["paper_id"]
    two = {"item_id": f"{pid}|two", "title": paper["title"], "year": paper["year"], "options": [gold, greedy],
           "labels": ["gold", "greedy"]}
    eight = {"item_id": f"{pid}|eight", "title": paper["title"], "year": paper["year"], "options": [gold, greedy, *own],
             "labels": ["gold", "greedy", *labels]}
    return two, eight


def main(argv=None, model=None, tokenizer=None) -> Path:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="routes.yaml", help="experiment file: a path, or a name in experimental/config/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pools-from", default=None, metavar="routes/<run id>",
                    help="take the starts and cues pools from that complete run (same generation settings and papers)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    exp_file, cfg = read_config(a.exp)
    model_spec(cfg["model"])
    papers = read_jsonl(path("data") / "inputs" / cfg["papers"])
    if a.limit is not None:
        papers = papers[:a.limit]
    if not papers:
        raise RunConfigError("no papers")
    tag = (a.tag or cfg["tag"]) + (f"-{default_tag(a.limit)}" if a.limit is not None else "")
    run_dir = new_run_dir(STUDY, cfg["model"], tag)
    source, reuse_inputs = check_reuse(a.pools_from, cfg, papers) if a.pools_from else (None, [])
    settings = {**{k: cfg[k] for k in (*RUN_KEYS, *READ_KEYS)}, "limit": a.limit, "n_papers": len(papers),
                "pools_from": run_ref(source) if source else None}
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS)
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   inputs=[file_entry(path("data") / "inputs" / cfg["papers"]), *reuse_inputs],
                   upstream_runs=[run_ref(source)] if source else [])

    view = [method_view(p) for p in papers]
    by_id = {p["paper_id"]: p for p in view}
    base = pools(model, tokenizer, view, cfg, source, settings)
    actual = {arm: sum(c["prompt_tokens"] + c["new_tokens"] for v in by_paper.values() for c in v["candidates"])
              + sum(v["overhead_tokens"] for v in by_paper.values()) for arm, by_paper in base.items()}
    got = prefix_pools(base, cfg["prefix_ks"])
    arm_names = sorted(got)
    candidates, answers, items, item_of = [], [], [], []
    for p in view:
        pid = p["paper_id"]
        greedy = {"arm": "greedy", "text": p["greedy_text"], "finish_reason": p["greedy_finish"]}
        for arm in ("greedy", *arm_names):
            cands = [greedy] if arm == "greedy" else got[arm][pid]["candidates"]
            if arm != "greedy":
                candidates += [{"paper_id": pid, "candidate": j, **c, "arm": arm, "overhead_tokens": got[arm][pid]["overhead_tokens"]}
                               for j, c in enumerate(cands)]
            ds = distinct(cands)
            answers += [{"paper_id": pid, "arm": arm, "answer": k, **d,
                         "overhead_tokens": 0 if arm == "greedy" else got[arm][pid]["overhead_tokens"]} for k, d in enumerate(ds)]
            k = len(got[arm][pid]["candidates"]) if arm != "greedy" else 0
            item = choice_items(p, arm, ds, cfg["choice_max_options"]) if arm != "greedy" and k in cfg["choice_ks"] else None
            if item is not None:
                items.append(item)
                item_of.append((pid, arm))
    unique = sorted({(r["paper_id"], r["text"]) for r in answers})       # nested pools share texts: each scored once
    scored = dict(zip(unique, forward_scores(model, tokenizer, by_id, unique, cfg["batch_size"])))
    for r in answers:
        r.update(scored[(r["paper_id"], r["text"])])
    chosen = choose(model, tokenizer, cfg["choice_template"], items, cfg["choice_orders"], cfg["batch_size"], cfg["seed"])
    choices = [{"paper_id": pid, "arm": arm, "answer_index": it["answer_index"], **c}
               for (pid, arm), it, c in zip(item_of, items, chosen)]

    diag, where = [], []
    for p in papers:                                        # the diagnostic: gold supplied, never used by the arms above
        q = diagnostic_items(p, cfg["diag_alternatives"])
        if q is not None:
            diag += list(q)
            where += [(p["paper_id"], "two", q[0]["labels"]), (p["paper_id"], "eight", q[1]["labels"])]
    judged = []
    for size, orders in (("two", 2), ("eight", cfg["diag_orders"])):
        idx = [i for i, w in enumerate(where) if w[1] == size]
        for i, c in zip(idx, choose(model, tokenizer, cfg["choice_template"], [diag[i] for i in idx], orders,
                                    cfg["batch_size"], cfg["seed"])):
            judged.append({"paper_id": where[i][0], "question": size, "labels": where[i][2], **c})

    for name, rows in (("candidates", candidates), ("answers", answers), ("choices", choices), ("judge", judged)):
        compress_jsonl(write_jsonl(run_dir / f"{name}.jsonl", rows))
    tokens = {arm: sum(c["prompt_tokens"] + c["new_tokens"] for c in candidates if c["arm"] == arm)
              + sum(got[arm][pid]["overhead_tokens"] for pid in by_id) for arm in arm_names}
    write_run_card(run_dir, written={"papers": len(papers), "candidates": len(candidates), "answers": len(answers),
                                     "choices": len(choices), "judge": len(judged), "arm_tokens": tokens,
                                     "pool_tokens_generated": actual, "forward_scorings": len(unique)})
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "papers": len(papers), "candidates": len(candidates), "arm_tokens": tokens}))
    return run_dir


if __name__ == "__main__":
    main()
