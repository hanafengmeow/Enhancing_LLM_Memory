"""Score each candidate author list as the answer to the open question, under the paper's own title and under the
control titles of a finished reverse pass (study reverse_score, its README.md), on a GPU:

    python experimental/scripts/reverse_score/run_forward.py --reverse-run reverse_score/<run id>

The examples are the reverse run's own (the same papers, sides and control titles, read from its controls.jsonl), so
the two directions are compared title by title. Writes data/runs/reverse_score/<the reverse run's id>-forward/:
rows.jsonl.gz (one row per paper, side and title, the per-token log probabilities of the answer) and run.json, which
records how the own-title scores compare with BiPO's saved ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shared_core.common.config import model_spec, use_experiment
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, write_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, file_entry, is_finished,
                                     new_run_dir, read_run_card, resolve_run, run_ref, write_run_card)

from experimental.reverse_score import forward, inputs
from experimental.reverse_score.examples import build_examples, check_scored

EXPERIMENT, STUDY = "experimental", "reverse_score"


def main(argv=None, model=None, tokenizer=None, question_of=None) -> Path:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``, ``question_of``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reverse-run", required=True, help="the finished reverse pass: reverse_score/<run id>")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    src = resolve_run(a.reverse_run)
    if not is_finished(src):
        raise RunConfigError(f"{a.reverse_run} is not complete")
    cfg = read_run_card(src)["settings"]
    if "years" not in cfg:
        raise RunConfigError(f"{a.reverse_run} was made before the experiment file named the years file: run the reverse pass again")

    pairs = inputs.load_pairs(cfg)
    controls = {r["paper_id"]: r["controls"] for r in iter_jsonl_resume(src / "controls.jsonl")}
    pairs = [p for p in pairs if p["paper_id"] in controls]                    # a --limit reverse run scored the first papers only
    if len(pairs) != len(controls):
        raise RunConfigError(f"{a.reverse_run}: its controls name papers the pairs file does not hold")
    examples = build_examples(pairs, controls, inputs.title_pool(cfg))

    date, _, tag = src.name.split("_", 2)[0], None, src.name.split("_", 2)[2]
    run_dir = new_run_dir(STUDY, cfg["model"], tag + "-forward", date=date)
    settings = {"reverse_run": run_ref(src), "model": cfg["model"], "batch_size": cfg["batch_size"],
                "n_papers": len(pairs), "n_examples": len(examples)}
    from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=a.accept_code_change)
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    identity = model_identity(model, tokenizer)
    if any(cfg.get(k) != identity[k] for k in IDENTITY_KEYS):
        raise RunConfigError(f"{a.reverse_run} was scored with other weights or another chat template than this model's")
    if question_of is None:
        from shared_core.prompt import open_prompt
        question_of = lambda title, year: open_prompt(tokenizer, title, year)        # noqa: E731
    with_questions = forward.forward_examples(examples, pairs, inputs.years(cfg), question_of)
    settings = {**settings, **identity}
    check_settings(run_dir, settings, accept_code_change=a.accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, upstream_runs=[run_ref(src)],
                   inputs=[file_entry(inputs.inputs_dir() / cfg[k]) for k in ("pairs", "forward", "titles", "years")])

    scored = forward.score_answers(model, tokenizer, with_questions, batch_size=cfg["batch_size"])
    check_scored(examples, scored, logps_key="answer_logps")
    saved = forward.compare_with_saved(scored, pairs)
    compress_jsonl(write_jsonl(run_dir / "rows.jsonl", scored))
    write_run_card(run_dir, written={"rows": len(scored), "papers": len(pairs)}, own_title_vs_saved=saved)
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "rows": len(scored), "papers": len(pairs), "own_title_vs_saved": saved}))
    return run_dir


if __name__ == "__main__":
    main()
