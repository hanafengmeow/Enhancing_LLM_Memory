"""The speed test (segment 1 of docs/runs/caa_v3.md): what Step 1 and the gap stage will ask, on real papers, at
several batch sizes; each batched result checked against the one-at-a-time result with the tolerances of
base.yaml batching; the checks only a GPU job can answer (stop tokens, attention, memory, letter mass on the
real prompts); the batch sizes to use and the estimate for the full Step 1. No run folder: the log is the result.

    python scripts/cluster/bench_model.py [--model qwen3-32b] [--exp config/experiments/filter_v3_measure.yaml]
                                          [--papers 50] [--batch-sizes 1 8 32]

The three paths, each built by the stage code that runs it (no prompt is written here):
  letters     the multiple choice of Step 1: the kinds and orders of the experiment file (team, team_b,
              coauthor x 4 orders) through stages/filter/measure/mc.py mc_tasks, read as Step 1 stores it
              (llm/scoring.letter_readout_batch, the top tokens Step 1 keeps: measure/run.option_defaults);
  answers     the open question as stages/filter/measure/run.py asks it (greedy, base.yaml model.max_new_tokens);
  candidates  the texts the gap stage scores (stages/gap/results.candidate_texts of data/prepared/candidates.jsonl,
              with the first name the model wrote in its answer here, measure/run.open_row), with the prompt
              cache as the gap stage scores them, against the plain path (no cache, one text per pass).
Batch 1 is the reference of letters and answers. Every other run passes or fails the checks of base.yaml batching;
the batch size to use for a path is the largest that fitted in GPU memory and passed (llm/batching.bench_batch_sizes).

What stays here and why: the inputs come from two stages (filter's mc_tasks and open_row, gap's candidate_texts),
and only a script may combine two stages' modules (a stage reads another one only through its results.py, and
llm/ cannot import stages/); so the script builds the three workloads from those calls, hands them to
llm/batching.bench_batch_sizes, adds up the Step 1 hours from the stages' counts and prints. No prompt,
threshold or rule is defined here.
"""

import argparse
import math
from collections import Counter

DEFAULT_EXP = "config/experiments/filter_v3_measure.yaml"   # the Step 1 experiment whose questions are timed
WIDTH = 10                                                  # the column of the path names in the log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="a config/models.yaml name (default: base.yaml model.default)")
    ap.add_argument("--exp", default=DEFAULT_EXP, help=f"the Step 1 experiment file whose questions are timed (default {DEFAULT_EXP})")
    ap.add_argument("--papers", type=int, default=50, help="how many papers, evenly spaced through data/prepared/papers_9108.csv")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32],
                    help="prompts (or candidate texts) per batch; 1, the reference, is always run")
    args = ap.parse_args()

    from elm import cli
    from elm.common.config import model_spec
    from elm.llm.batching import timed_call
    from elm.llm.loading import load_model

    with cli.clean_exit():
        spec = model_spec(args.model)
        inputs = read_inputs(args.exp, args.papers)            # every file is read before the model is loaded
    print(f"loading {spec['name']} ({spec['hf_id']}) for {len(inputs['papers'])} papers of {args.exp} ...", flush=True)
    loaded = timed_call(lambda: load_model(spec["hf_id"]))
    if not loaded.fits:
        raise SystemExit("the model does not fit in GPU memory")
    model, tok = loaded.out
    run_bench(model, tok, inputs, args.batch_sizes, loaded)


def read_inputs(exp_file: str, n_papers: int) -> dict:
    """Everything the bench asks, read before the model is loaded (a missing file stops it at once): the Step 1
    experiment (grid.kinds, orders, noise re-run, batch sizes; papers.limit), ``n_papers`` papers evenly spaced
    through papers_9108.csv (the spacing of a smoke test), each kind's items (measure/run.py KINDS) and the gap
    stage's candidate rows; and the counts of the full Step 1: the papers it asks, and the orders of each kind
    and the papers with a candidates row among them."""
    from elm.authorship.papers import load_candidate_papers
    from elm.common.config import ConfigError, load_experiment
    from elm.stages.filter.measure.mc import orders_to_ask
    from elm.stages.filter.measure.run import KINDS
    from elm.stages.prepare.results import load_candidates

    exp = load_experiment(exp_file, "filter")
    grid = exp.get("grid") or {}
    kinds = list(grid.get("kinds") or [])
    if not kinds or any(k not in KINDS for k in kinds):
        raise ConfigError(f"{exp_file}: grid.kinds must name multiple-choice kinds of {list(KINDS)}, got {kinds}")
    items = {k: KINDS[k][0]() for k in kinds}
    candidates = load_candidates()
    empty = [k for k, its in items.items() if not its] + ([] if candidates else ["candidates"])
    if empty:
        raise ConfigError(f"no prepared rows for {empty}: build them first (scripts/prepare/build_team_items.py; "
                          "coauthor: scripts/prepare/build_coauthor_items.py)")
    asked = [p["paper_id"] for p in load_candidate_papers((exp.get("papers") or {}).get("limit"))]
    n_orders = orders_to_ask(items, grid.get("orders"))
    return {"exp_file": exp_file, "grid": grid, "papers": load_candidate_papers(n_papers), "items": items,
            "n_orders": n_orders, "candidates": candidates,
            "full": {"papers": len(asked), "orders": {k: n_orders * sum(pid in its for pid in asked) for k, its in items.items()},
                     "candidate_papers": sum(pid in candidates for pid in asked)}}


def run_bench(model, tok, inputs: dict, batch_sizes, loaded=None) -> dict:
    """Ask the bench papers every path at every batch size (1 first: the reference), print one block per path
    and batch size (time per item, peak GPU memory, the checks), the stop-token and letter-mass diagnostics, the
    batch sizes to use and the estimate for the full Step 1. ``loaded``: the timed load (``timed_call``).
    Returns ``{"recommended": {path: batch size}, "checks": {path: {batch size: [Check] or None}}}``."""
    from elm.authorship.questions.mc4 import LETTERS4
    from elm.authorship.questions.open import open_messages
    from elm.common.config import load_config
    from elm.llm.batching import ANSWERS, CANDIDATES, LETTERS, batching_tolerances, bench_batch_sizes, timed_call
    from elm.llm.chat import render_chat
    from elm.llm.generation import generate_batch
    from elm.llm.scoring import candidate_logprobs, letter_readout_batch
    from elm.stages.filter.measure.mc import letter_mass_floor, mc_tasks
    from elm.stages.filter.measure.open import open_row
    from elm.stages.filter.measure.run import option_defaults
    from elm.stages.gap.results import candidate_texts

    cfg, measure = load_config(), option_defaults()          # Step 1's own defaults (checked), the grid on top
    top_k = int(inputs["grid"].get("top_tokens") or measure["top_tokens"])
    max_new = int(cfg["model"]["max_new_tokens"])
    tolerances = batching_tolerances()            # read before any GPU work: a broken base.yaml stops here
    papers = inputs["papers"]
    print_setup(model, tok, loaded)

    tasks = {k: mc_tasks(tok, papers, k, its, inputs["n_orders"], set()) for k, its in inputs["items"].items()}
    prompts = [render_chat(tok, open_messages(p["title"], p["year"])) for p in papers]
    n_orders = sum(map(len, tasks.values()))
    if not n_orders:
        raise SystemExit("no multiple-choice order among the bench papers")

    def letters(b):
        return [r for k in tasks for r in letter_readout_batch(model, tok, [t["prompt"] for t in tasks[k]], LETTERS4,
                                                               batch_size=b, top_k=top_k)]

    def answers(b):
        return generate_batch(model, tok, prompts, max_new, batch_size=b)

    first = next(t["prompt"] for k in tasks for t in tasks[k][:1])        # one untimed pass of each kind of call
    timed_call(lambda: (letter_readout_batch(model, tok, [first], LETTERS4), generate_batch(model, tok, prompts[:1], 2)))
    print(f"\nletters: {n_orders} orders ({', '.join(f'{k} {len(t)}' for k, t in tasks.items())}) of {len(papers)} papers")
    benches = {LETTERS: bench_batch_sizes(LETTERS, letters, batch_sizes, tolerances=tolerances,
                                          report=printer(LETTERS, (n_orders, "order"), (len(papers), "paper")))}
    print(f"\nanswers: the open question for {len(papers)} papers, at most {max_new} new tokens")
    benches[ANSWERS] = bench_batch_sizes(ANSWERS, answers, batch_sizes, tolerances=tolerances,
                                         report=printer(ANSWERS, (len(papers), "answer"), describe=lambda a: answer_stops(a, tok)))
    if not benches[ANSWERS].reference.fits:
        raise SystemExit("the open answers do not fit in GPU memory one at a time: no own first names, no candidates")

    sets = [(i, [t for _, _, t, _ in candidate_texts(inputs["candidates"][p["paper_id"]], open_row(p, g, 0)["own_first_name"])])
            for i, (p, g) in enumerate(zip(papers, benches[ANSWERS].reference.out)) if p["paper_id"] in inputs["candidates"]]
    n_texts = sum(len(t) for _, t in sets)

    def candidates(b, cache=True):
        return [s for i, texts in sets for s in candidate_logprobs(model, tok, prompts[i], texts, batch_size=b, cache_prompt=cache)]

    print(f"\ncandidates: {n_texts} texts of {len(sets)} papers ({n_texts / max(len(sets), 1):.1f} per paper: the lists, the "
          "own first name, each true author alone); reference: no prompt cache, one text per pass")
    benches[CANDIDATES] = bench_batch_sizes(CANDIDATES, candidates, batch_sizes, reference=lambda: candidates(1, cache=False),
                                            tolerances=tolerances, report=printer(CANDIDATES, (len(sets), "paper"), (n_texts, "text")))

    print_letter_mass(tasks, benches[LETTERS].reference, letter_mass_floor())
    recommended = {path: bench.batch_size for path, bench in benches.items()}
    per_item = {LETTERS: benches[LETTERS].per_item(n_orders), ANSWERS: benches[ANSWERS].per_item(len(papers)),
                CANDIDATES: benches[CANDIDATES].per_item(len(sets))}
    print_estimate(inputs, per_item, recommended, measure, loaded)
    checks = {path: bench.checks for path, bench in benches.items()}
    print_result(checks)
    return {"recommended": recommended, "checks": checks}


def printer(path: str, items: tuple, whole: tuple | None = None, describe=None):
    """The ``report`` of llm/batching.bench_batch_sizes for one path: a line per run (seconds per item of
    ``items`` = (count, unit) and per ``whole``, the peak GPU memory, ``describe(result)``), then its checks."""
    def report(label, t, checks):
        name = f"{'':{WIDTH}} reference" if label == "reference" else f"{path:{WIDTH}} batch {label:>3}"
        if not t.fits:
            print(f"{name}: does not fit in GPU memory", flush=True)
            return
        rates = [f"{t.seconds / n:.4f} s per {unit}" for n, unit in (items, whole or (0, "")) if n]
        print(f"{name}: {', '.join(rates)} | {peak(t)}" + (f" | {describe(t.out)}" if describe else ""), flush=True)
        for c in checks or []:
            print(f"{'':{WIDTH}}   {c.line()}", flush=True)
    return report


def peak(t) -> str:
    return f"peak GPU memory {t.peak_bytes / 2**30:.1f} GiB" if t.peak_bytes is not None else "no GPU"


def answer_stops(answers, tok) -> str:
    """How the answers ended: the finish reasons and how many stopped at <|im_end|> (most should; an answer
    cut at max_new_tokens has finish reason "length")."""
    from elm.llm.batching import TURN_END_TOKEN

    end_id = tok.convert_tokens_to_ids(TURN_END_TOKEN)
    at_end = sum(g.stop_token_id == end_id for g in answers)
    return (f"finish {dict(sorted(Counter(g.finish_reason for g in answers).items()))}; {at_end} of {len(answers)} ended "
            f"at {TURN_END_TOKEN} ({end_id}); {sum(g.n_tokens for g in answers) / max(len(answers), 1):.0f} new tokens on average")


def print_setup(model, tok, loaded) -> None:
    """The versions, the GPU, where the code and the weights come from, the load time and read speed, the model
    identity run.json will record, the attention implementation and the stop ids (generate stops at them)."""
    import sys

    import torch
    import transformers

    import elm
    from elm.llm.batching import TURN_END_TOKEN
    from elm.llm.generation import stop_token_ids
    from elm.llm.loading import ModelIdentityError, model_identity, weights_folder

    gpu = (f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB)"
           if torch.cuda.is_available() else "none (CPU)")
    print(f"gpu {gpu} | torch {torch.__version__} | transformers {transformers.__version__} | python {sys.executable} | "
          f"code {elm.__file__}")
    folder = weights_folder(getattr(model, "name_or_path", None))
    if loaded is not None:
        size = sum(f.stat().st_size for f in folder.glob("*.safetensors")) / 1e9 if folder else 0.0
        speed = f" ({size:.1f} GB of weights, {size / loaded.seconds:.2f} GB/s)" if size and loaded.seconds else ""
        print(f"load: {loaded.seconds:.0f} s{speed} | {peak(loaded)} after loading | weights from {folder}")
    try:
        identity = model_identity(model, tok)
    except ModelIdentityError as e:
        identity = f"ERROR: {e}"
    stops = sorted(stop_token_ids(model, tok))
    print(f"model identity: {identity} | attention: {getattr(model.config, '_attn_implementation', None)}")
    print(f"stop ids: {stops} {tok.convert_ids_to_tokens(stops)} | generation_config.eos_token_id: "
          f"{model.generation_config.eos_token_id} | tokenizer eos {tok.eos_token_id} ({tok.eos_token}), pad "
          f"{tok.pad_token_id} ({tok.pad_token}) | {TURN_END_TOKEN} = {tok.convert_tokens_to_ids(TURN_END_TOKEN)}", flush=True)


def print_letter_mass(tasks: dict, reference, floor: float) -> None:
    """Per kind, on the batch-1 readouts (``reference``, a Timed): the mean probability mass on the four letters
    (Step 1 stops when a kind's first orders average below label.letter_mass_min) and the most frequent most
    probable next tokens."""
    if not reference.fits:
        print("\nletter mass: the letters did not fit in GPU memory")
        return
    print(f"\nletter mass at batch 1 (Step 1 stops when a kind's first orders average below label.letter_mass_min = {floor}):")
    i = 0
    for kind, kind_tasks in tasks.items():
        rows, i = reference.out[i:i + len(kind_tasks)], i + len(kind_tasks)
        if not rows:
            print(f"  {kind}: no order among the bench papers")
            continue
        mean = sum(r.mass for r in rows) / len(rows)
        top = Counter(r.top_tokens[0][1] for r in rows if r.top_tokens).most_common(5)
        print(f"  {kind}: mean {mean:.3f} over {len(rows)} orders{' (BELOW: Step 1 would stop)' if mean < floor else ''}; "
              f"most probable next token: {', '.join(f'{t!r} x{n}' for t, n in top)}")


def print_estimate(inputs: dict, per_item: dict, recommended: dict, measure_defaults: dict, loaded) -> None:
    """The batch sizes to use next to the experiment file's, and the GPU hours of the full Step 1 at them: the open
    answers, the multiple choice of every kind and order, the noise re-run at its own batch size (base.yaml
    filter.measure when the file has none), and the gap stage's candidates (segment 2's second job). Loading
    the model comes on top, once per job. ``per_item``: ``{path: {batch size: seconds per item}}``."""
    from elm.llm.batching import ANSWERS, CANDIDATES, LETTERS

    grid, full = inputs["grid"], inputs["full"]
    setting = {k: measure_defaults[k] if grid.get(k) is None else grid[k] for k in ("noise_rerun", "noise_batch_size")}
    print("\nbatch sizes to use (the largest that fitted and passed every check): "
          + ", ".join(f"{p} {'none' if b is None else b}" for p, b in recommended.items())
          + f" | {inputs['exp_file']} has mc_batch_size {grid.get('mc_batch_size')} (letters), batch_size "
            f"{grid.get('batch_size')} (answers)")
    parts = [("open answers", full["papers"], ANSWERS, recommended[ANSWERS]),
             ("multiple choice (" + ", ".join(f"{k} {n:,}" for k, n in full["orders"].items()) + " orders)",
              sum(full["orders"].values()), LETTERS, recommended[LETTERS]),
             ("noise re-run", min(int(setting["noise_rerun"]), full["papers"]), ANSWERS, int(setting["noise_batch_size"]))]
    print(f"estimate of Step 1 ({full['papers']:,} papers of {inputs['exp_file']}), GPU time without loading the model:")
    total = 0.0
    for name, n, path, b in parts:
        s = per_item[path].get(b)
        total += n * s / 3600 if s is not None else math.nan
        print(f"  {name}: {n:,} x " + (f"{s:.4f} s = {n * s / 3600:.2f} h (batch {b})" if s is not None
                                       else f"? (batch {b} not measured or did not fit)"))
    load = f"{loaded.seconds / 60:.1f} min here" if loaded is not None else "not measured"
    print(f"  Step 1 in all: {total:.2f} h, plus loading the model once per job ({load})")
    s = per_item[CANDIDATES].get(recommended[CANDIDATES])
    if s is not None:
        print(f"  gap candidates (segment 2's second job): {full['candidate_papers']:,} papers x {s:.4f} s = "
              f"{full['candidate_papers'] * s / 3600:.2f} h (batch {recommended[CANDIDATES]})")


def print_result(checks: dict) -> None:
    """One line: PASS when every batch size of every path fitted and passed; else what failed (docs/runs/caa_v3.md
    segment 1, "Stop if")."""
    failed = [f"{p} batch {b} ({'does not fit' if cs is None else ', '.join(c.name for c in cs if not c.passed)})"
              for p, by_b in checks.items() for b, cs in by_b.items() if cs is None or not all(c.passed for c in cs)]
    print("\nRESULT: " + ("PASS: every batched path equals one at a time within base.yaml batching" if not failed else
                          "FAIL: " + "; ".join(failed) + ". A failing path runs only at the batch size given above "
                          "(none or 1: fix llm/ before any batched run of it; docs/runs/caa_v3.md segment 1)"), flush=True)


if __name__ == "__main__":
    main()
