"""Score the known title under each candidate author list (study reverse_score, its README.md), on a GPU:

    python experimental/scripts/reverse_score/run.py [--exp reverse_score.yaml] [--limit N] [--tag T]

Reads the copied pairs and BiPO's forward scores (inputs.py), lets scoring.py choose each paper's control titles and
score every (paper, side, title), and writes data/runs/reverse_score/<date>_<model>_<tag>/: rows.jsonl.gz (one row per
paper, side and title, with the per-token log probabilities of the title), controls.jsonl (one line per paper: its
control titles and which share its author block), run.json. Nothing is normalised, compared or thresholded here: read.py does
that from the rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shared_core.common.config import check_keys, model_spec, use_experiment
from shared_core.common.files import compress_jsonl, write_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, new_run_dir, write_run_card)

from experimental.reverse_score import inputs
from experimental.reverse_score.examples import build_examples, check_scored, control_report

EXPERIMENT, STUDY = "experimental", "reverse_score"
KEYS = ("model", "pairs", "pairs_sha256", "forward", "titles", "group", "version", "template", "control_titles", "seed",
        "batch_size", "tag")
FOLDER = Path(__file__).resolve().parents[2]


def read_config(exp: str) -> tuple[Path, dict]:
    exp_file = Path(exp) if Path(exp).exists() else FOLDER / "config" / exp
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), KEYS, str(exp_file))
    missing = [k for k in KEYS if k not in cfg]
    if missing:
        raise RunConfigError(f"{exp_file} lacks {missing}")
    if cfg["template"].count("{candidate}") != 1:
        raise RunConfigError(f"{exp_file}: template must hold {{candidate}} exactly once")
    return exp_file, cfg


def main(argv=None, model=None, tokenizer=None) -> Path:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="reverse_score.yaml", help="experiment file: a path, or a name in experimental/config/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    from experimental.reverse_score import scoring           # Codex's module (README.md, "Who writes what")
    exp_file, cfg = read_config(a.exp)
    model_spec(cfg["model"])

    rows, pool = inputs.load_pairs(cfg), inputs.title_pool(cfg)
    if a.limit is not None:
        rows = rows[:a.limit]
    targets = [{k: r[k] for k in ("paper_id", "title", "field", "citation_bin", "part")} for r in rows]
    public_pool = [{k: p[k] for k in ("paper_id", "title", "field", "citation_bin", "part")} for p in pool]   # no author column
    controls = scoring.select_control_titles(targets, public_pool, count=cfg["control_titles"], seed=cfg["seed"])
    report = control_report(rows, controls, pool, cfg["control_titles"])
    examples = build_examples(rows, controls, pool)

    tag = (a.tag or cfg["tag"]) + (f"-{default_tag(a.limit)}" if a.limit is not None else "")
    run_dir = new_run_dir(STUDY, cfg["model"], tag)
    settings = {**{k: cfg[k] for k in KEYS if k != "tag"}, "limit": a.limit, "n_papers": len(rows), "n_examples": len(examples)}
    check_settings(run_dir, settings, accept_code_change=a.accept_code_change)
    from shared_core.llm.loading import load_model, model_identity
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   model_identity=model_identity(model, tokenizer), controls=report,
                   inputs=[file_entry(inputs.inputs_dir() / cfg[k]) for k in ("pairs", "forward", "titles")])

    scored = scoring.score_titles(model, tokenizer, examples, template=cfg["template"], batch_size=cfg["batch_size"])
    check_scored(examples, scored)
    by_id = {p["paper_id"]: p for p in pool}
    write_jsonl(run_dir / "controls.jsonl", [{"paper_id": r["paper_id"], "controls": controls.get(r["paper_id"], []),
                                              "same_block": [c for c in controls.get(r["paper_id"], []) if by_id[c]["block_id"] == r["block_id"]]}
                                             for r in rows])
    compress_jsonl(write_jsonl(run_dir / "rows.jsonl", scored))
    write_run_card(run_dir, written={"rows": len(scored), "papers": len(rows)})
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "rows": len(scored), "papers": len(rows), "controls": report}))
    return run_dir


if __name__ == "__main__":
    main()
