"""Step 3 (steer): steer the open answer with a vector and measure the effect.

For every (vector, layer L, alpha) the vector's row ``v[L]`` times alpha is
added to the output of decoder layer L (``model.model.layers[L]``) through a
forward hook (``llm.hooks.SteeringHook``), either at **all** positions or only
at the **generated** tokens (prompt untouched). The model then answers the
open question with greedy decoding exactly as in the filter stage, the answer
is scored with the shared scorer, and the log-probability of the TRUE author
list under steering is computed (the gap method, teacher forcing with the
same hook).

alpha = 0 (no steering) is always run once as the baseline.
Output: data/runs/steer/<date>_<model>_<tag>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tqdm import tqdm

from ...authorship.metrics.recall import Scorer
from ...authorship.questions.open import open_messages, true_list_text
from ...common import runs
from ...common.config import ConfigError, load_config, model_spec
from ...common.files import nan_to_none, read_jsonl
from ...llm.chat import render_chat
from ...llm.hooks import SteeringHook
from ...llm.local import continuation_logprobs, generate_greedy
from ..split.results import ALREADY_RIGHT, SPLITS, TUNE, limit_per_split, papers_for, require_split
from ..vectors.results import caa_vectors, load_all_vectors
from .report import summarize_scores, summarize_steer
from .results import BASELINE, RESULTS_FILE, SCORES_FILE, STAGE

POSITIONS = {"all": "all", "generated_only": "generated"}   # our names -> SteeringHook names
SPLIT_GROUPS = (*SPLITS, ALREADY_RIGHT)                     # the split groups a steer run can answer


def parse_layers(spec, n_layers: int) -> list[int]:
    """``"every_4th"`` -> 0, 4, 8, ...; ``"all"`` -> every layer; a list -> itself."""
    if isinstance(spec, str):
        if spec == "all":
            return list(range(n_layers))
        if spec.startswith("every_"):
            k = int(spec[len("every_"):].rstrip("thndsr"))
            return list(range(0, n_layers, k))
        return [int(x) for x in spec.replace(",", " ").split()]
    return [int(x) for x in spec]


class _NoHook:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@torch.no_grad()
def answer_with_steering(model, tokenizer, paper: dict, vector: torch.Tensor | None, layer: int, alpha: float,
                         positions: str, max_new_tokens: int, with_logp: bool = True) -> dict:
    """Generate the open answer (and the true list's log-probability) under one steering setting."""
    prompt_text = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    hook = (_NoHook() if vector is None or alpha == 0 else
            SteeringHook(model, layer, vector[layer], alpha=alpha, positions=POSITIONS[positions]))
    with hook:
        text = generate_greedy(model, tokenizer, prompt_text, max_new_tokens)
    rec = {"generated_text": text, "logp_true_total": None, "logp_true_mean": None}
    if with_logp:
        total, mean = score_with_steering(model, tokenizer, paper, vector, layer, alpha, positions)
        rec.update(logp_true_total=total, logp_true_mean=mean)
    return rec


@torch.no_grad()
def score_with_steering(model, tokenizer, paper: dict, vector: torch.Tensor | None, layer: int, alpha: float,
                        positions: str) -> tuple[float, float]:
    """Log-probability (total, per token) of the TRUE author list as the answer to the open question,
    with the vector added (teacher forcing, one forward pass; nothing is generated)."""
    prompt_text = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    n_prompt = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    hook = (_NoHook() if vector is None or alpha == 0 else
            SteeringHook(model, layer, vector[layer], alpha=alpha, positions=POSITIONS[positions], prompt_len=n_prompt))
    with hook:
        total, mean, _ = continuation_logprobs(model, tokenizer, prompt_text, [true_list_text(paper["authors"])])[0]
    return total, mean


def settings_grid(vectors: dict[str, torch.Tensor], layers: list[int], alphas: list[float]) -> list[tuple]:
    """(vector name, layer, alpha) for every combination, plus the baseline once."""
    grid = [(BASELINE, -1, 0.0)]
    for name in vectors:
        for layer in layers:
            for alpha in alphas:
                if alpha != 0:
                    grid.append((name, layer, float(alpha)))
    return grid


def steer_papers(model, tokenizer, run_dir: str | Path, papers: list[dict], vectors: dict[str, torch.Tensor],
                 layers: list[int], alphas: list[float], positions: str = "all", split: str = "tune",
                 max_new_tokens: int | None = None, resume: bool = True, model_id: str = "",
                 vectors_run: str = "", card_fields: dict | None = None) -> Path:
    """Run the whole (vector, layer, alpha) grid on ``papers``; one JSON line
    per (setting, paper) in ``steer_results.jsonl`` (resumable). Then write
    comparison.csv, comparison_by_bin.csv, run.json and README.md. ``card_fields``
    go into run.json (split, experiment file)."""
    cfg = load_config()
    max_new_tokens = max_new_tokens or int(cfg["model"]["max_new_tokens"])
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / RESULTS_FILE
    settings = {"step": STAGE, "model": model_id, "split": split, "positions": positions,
                "max_new_tokens": max_new_tokens, "vectors_run": vectors_run}
    runs.check_settings(run_dir, settings)
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model_id, settings=settings,
                            status="started", upstream_runs=[vectors_run] if vectors_run else [], **(card_fields or {}))
    elif card_fields:
        runs.write_run_card(run_dir, **card_fields)

    done = set()
    if resume:
        done = {(r["vector"], r["layer"], r["alpha"], r["paper_id"]) for r in read_jsonl(out)}
    grid = settings_grid(vectors, layers, alphas)
    tasks = [(s, p) for s in grid for p in papers if (*s, p["paper_id"]) not in done]
    print(f"[steer] {len(grid)} settings x {len(papers)} papers = {len(grid) * len(papers)} answers, {len(tasks)} to do -> {run_dir}")
    scorer = Scorer()
    with open(out, "a", encoding="utf-8") as f:
        for (name, layer, alpha), p in tqdm(tasks, desc=f"steer {split}"):
            vec = vectors.get(name) if name != BASELINE else None
            r = answer_with_steering(model, tokenizer, p, vec, layer, alpha, positions, max_new_tokens)
            s = scorer.score(p["authors"], r["generated_text"])
            rec = {"vector": name, "layer": layer, "alpha": alpha, "paper_id": p["paper_id"],
                   "citation_bin": p.get("citation_bin"), "split": split, "generated_text": r["generated_text"],
                   "m": s["m"], "h": s["h"], "u": s["u"], "hr2": s["hr2"], "hr4": s["hr4"], "hr5": s["hr5"],
                   "perfect": s["perfect"], "n_names": s["n_names"],
                   "logp_true_total": r["logp_true_total"], "logp_true_mean": r["logp_true_mean"]}
            f.write(json.dumps(nan_to_none(rec), ensure_ascii=False) + "\n")
            f.flush()
    summarize_steer(run_dir)
    return run_dir


def score_papers(model, tokenizer, run_dir: str | Path, papers: list[dict], vectors: dict[str, torch.Tensor],
                 layers: list[int], alphas: list[float], positions: str = "all", split: str = "tune",
                 resume: bool = True, model_id: str = "", vectors_run: str = "", card_fields: dict | None = None) -> Path:
    """The fast layer screen (--score-only): for every (vector, layer, alpha) and paper, only the
    log-probability of the TRUE list under steering (one forward pass, no answer is generated), plus
    the alpha-0 baseline. One JSON line per (setting, paper) in steer_scores.jsonl (resumable);
    then layer_scores.csv: per setting, the mean change against the baseline of the same papers."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / SCORES_FILE
    settings = {"step": STAGE, "mode": "score_only", "model": model_id, "split": split, "positions": positions,
                "vectors_run": vectors_run}
    runs.check_settings(run_dir, settings)
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model_id, settings=settings,
                            status="started", upstream_runs=[vectors_run] if vectors_run else [], **(card_fields or {}))
    elif card_fields:
        runs.write_run_card(run_dir, **card_fields)

    done = {(r["vector"], r["layer"], r["alpha"], r["paper_id"]) for r in read_jsonl(out)} if resume else set()
    grid = settings_grid(vectors, layers, alphas)
    tasks = [(s, p) for s in grid for p in papers if (*s, p["paper_id"]) not in done]
    print(f"[steer score-only] {len(grid)} settings x {len(papers)} papers = {len(grid) * len(papers)} scores, {len(tasks)} to do -> {run_dir}")
    with open(out, "a", encoding="utf-8") as f:
        for (name, layer, alpha), p in tqdm(tasks, desc=f"score {split}"):
            vec = vectors.get(name) if name != BASELINE else None
            total, mean = score_with_steering(model, tokenizer, p, vec, layer, alpha, positions)
            rec = {"vector": name, "layer": layer, "alpha": alpha, "paper_id": p["paper_id"],
                   "citation_bin": p.get("citation_bin"), "split": split,
                   "logp_true_total": total, "logp_true_mean": mean}
            f.write(json.dumps(nan_to_none(rec), ensure_ascii=False) + "\n")
            f.flush()
    summarize_scores(run_dir)
    return run_dir


def run_steer(vectors_run: str | None, model: str | None = None, split: str = TUNE, vectors: list[str] | None = None,
              layers=None, alphas: list[float] | None = None, positions: str | None = None,
              tag: str | None = None, run_dir: str | None = None, split_tag: str = "v1",
              limit: int | None = None, experiment: str | None = None, score_only: bool = False) -> Path:
    """The entry point of scripts/steer/run.py (model: a models.yaml name; default base.yaml ->
    model.default). ``layers``: "every_4th", "all", or layer numbers. The upstream runs are checked first."""
    from ...llm.local import load_model

    if not vectors_run:
        raise ConfigError("name the vectors run: --vectors-run vectors/caa/<run id> (or vectors_run: in the experiment)")
    if isinstance(split, (list, tuple)):                   # papers.splits of an experiment file
        if len(split) != 1:
            raise ConfigError(f"a steer run answers one split group, got {list(split)}")
        split = split[0]
    if split not in SPLIT_GROUPS:
        raise ConfigError(f"unknown split group {split!r}; choose from {SPLIT_GROUPS}")
    s3 = load_config()["steer"]
    spec, smoke = model_spec(model), limit is not None
    vec_dir = runs.check_upstream(vectors_run, spec["name"], smoke)
    split_df, card = require_split(split_tag, spec["name"], smoke)
    all_vectors = load_all_vectors(vec_dir)
    if vectors:
        missing = [v for v in vectors if v not in all_vectors]
        if missing:
            raise SystemExit(f"vectors not found in {vec_dir}: {missing}; available: {sorted(all_vectors)}")
        all_vectors = {k: all_vectors[k] for k in vectors}
    else:                                                  # default: CAA vectors and controls, never contrast B
        left_out = sorted(set(all_vectors) - set(caa_vectors(all_vectors)))
        all_vectors = caa_vectors(all_vectors)
        if left_out:
            print(f"[steer] not CAA, left out (name them with --vectors to use them): {left_out}")
    if not all_vectors:
        raise SystemExit(f"no vectors_*.pt in {vec_dir}")

    papers, _ = papers_for(split_df[split_df["split"] == split], card["source_run"])
    papers = limit_per_split(papers, limit)

    hf_id = spec["hf_id"]
    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    n_layers = int(m.config.num_hidden_layers)
    if layers is not None and not isinstance(layers, (list, tuple)):
        layers = [layers]                                  # one value from an experiment file
    layers = [str(x) for x in layers] if layers else None
    layer_spec = layers[0] if layers and len(layers) == 1 and not layers[0].isdigit() else (layers or s3["layers"])
    layer_list = parse_layers(layer_spec, n_layers)
    bad = [L for L in layer_list if L >= n_layers]
    if bad:
        raise SystemExit(f"layers {bad} do not exist (model has {n_layers})")
    alphas = alphas or list(s3["alphas"])
    positions = positions or s3["positions"]

    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or (f"{split}_scores" if score_only else split))
    fields = {"split_name": split_tag, **runs.experiment_entry(experiment)}
    run = score_papers if score_only else steer_papers
    run(m, tokenizer, run_dir, papers, all_vectors, layer_list, [float(a) for a in alphas],
        positions=positions, split=split, model_id=hf_id, vectors_run=runs.run_ref(vec_dir), card_fields=fields)
    print(f"done -> {run_dir}")
    return run_dir
