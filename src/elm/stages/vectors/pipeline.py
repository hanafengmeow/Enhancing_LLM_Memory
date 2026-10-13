"""Step 2 (vectors): build the steering vectors from the build papers of a split.

1. For every contrast method chosen (base.yaml -> vectors.variants), one
   difference vector per build paper (methods/, collected by diffs.py)
   -> diffs_<variant>.pt (resumable).
2. Aggregate them (mean, wmean, median, pca; methods/aggregation.py)
   -> vectors_<variant>_<agg>.pt. A gap run's margins weight ``wmean``.
3. Controls: random vectors with the norm of the first mean vector
   (vectors_random<k>.pt) and the old team's construction (vectors_old_style.pt).
4. norms.csv, run.json, README.md and the row in data/INDEX.md.

Output: data/runs/vectors/caa/<date>_<model>_<tag>/ (CAA), or data/runs/vectors/open_names/... for a
run of that non-CAA method alone.
"""

from __future__ import annotations

from pathlib import Path

from ...common import runs
from ...common.config import load_config, model_spec
from ...common.files import sha256_file
from ..gap.results import load_margins
from ..split.results import ALREADY_RIGHT, BUILD, UNKNOWN, limit_per_split, papers_for, require_split, split_file, summary
from .diffs import collect_diffs
from .methods import check_variants, random_control, run_group
from .methods.aggregation import aggregate, weights_from_margins
from .methods.old_style import NAME as OLD_STYLE
from .methods.old_style import old_style, p1_states
from .methods.random_control import random_like
from .report import write_norms, write_readme
from .results import STAGE, save_vector


def run_vectors(model: str | None = None, tag: str | None = None, run_dir: str | None = None,
                split_tag: str = "v1", variants: list[str] | None = None, gap_run: str | None = None,
                limit: int | None = None, answers_run: str | None = None, experiment: str | None = None) -> Path:
    """The entry point of scripts/vectors/build.py (model: a models.yaml name; default base.yaml ->
    model.default). ``answers_run`` (the open answers of open_names) defaults to the split's source
    run. The upstream runs are checked first."""
    from ...llm.local import load_model

    cfg = load_config()
    vcfg = cfg["vectors"]
    variants = check_variants(list(variants) if variants else list(vcfg["variants"]))

    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    answers_run = answers_run or card["source_run"]
    upstream = [runs.run_ref(runs.check_upstream(answers_run, spec["name"], smoke))]
    if gap_run:
        upstream.append(runs.run_ref(runs.check_upstream(gap_run, spec["name"], smoke)))
    print(f"using split {split_tag}:\n{summary(split_df)}")
    papers, answers = papers_for(split_df, answers_run)
    papers = limit_per_split(papers, limit)
    build = [p for p in papers if p["split"] == BUILD]
    already_right = [p for p in papers if p["split"] == ALREADY_RIGHT]
    unknown = [p for p in papers if p["split"] == UNKNOWN]

    hf_id = spec["hf_id"]
    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit),
                                                              method=run_group(variants))
    settings = {"step": STAGE, "model": hf_id, "split_tag": split_tag, "limit": limit,
                "source_run": card["source_run"], "split_sha256": sha256_file(split_file(split_tag))}
    runs.check_settings(run_dir, settings)
    fields = {"upstream_runs": upstream, "split_name": split_tag, **runs.experiment_entry(experiment)}
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings,
                            status="started", **fields)

    margins = load_margins(gap_run) if gap_run else {}
    vectors, n_diffs = {}, {}
    for variant in variants:
        data = collect_diffs(m, tokenizer, build, variant, run_dir, answers=answers)
        if not data["paper_ids"]:
            print(f"[vectors] variant {variant}: no diffs, skipped")
            continue
        n_diffs[variant] = {"n_papers": len(data["paper_ids"]), "n_skipped": len(data["skipped"])}
        aggs = aggregate(data["diffs"], weights_from_margins(data["paper_ids"], margins), which=vcfg["aggregations"])
        for agg, v in aggs.items():
            vectors[f"{variant}_{agg}"] = v
            save_vector(run_dir, f"{variant}_{agg}", v, {"variant": variant, "aggregation": agg,
                        "n_papers": len(data["paper_ids"]), "position": data["position"],
                        "weights": "exp(gap margin)" if (agg == "wmean" and margins) else "equal"})

    if vectors:
        ref = next(v for k, v in vectors.items() if k.endswith("_mean"))
        for k in range(int(vcfg.get("n_random_controls", 3))):
            name = f"{random_control.NAME}{k}"
            vectors[name] = random_like(ref, seed=cfg["seed"] + k)
            save_vector(run_dir, name, vectors[name], {"control": "random, same norm per layer as the first mean vector"})
    if already_right and unknown:
        h_pos, h_neg = p1_states(m, tokenizer, already_right), p1_states(m, tokenizer, unknown)
        vectors[OLD_STYLE] = old_style(h_pos, h_neg)
        save_vector(run_dir, OLD_STYLE, vectors[OLD_STYLE], {"control": "old team's stage 14: mean P1 state of knows_and_says minus does_not_know",
                    "n_pos": len(already_right), "n_neg": len(unknown)})
    else:
        print("[vectors] no already_right or no unknown papers: old_style vector not built")

    norms = write_norms(run_dir, vectors)
    one_line = f"{len(vectors)} vectors from {len(build)} build papers; diffs per variant: {n_diffs}"
    runs.write_run_card(run_dir, status="complete", n_papers=len(build), n_vectors=len(vectors), diffs=n_diffs,
                        vectors=sorted(vectors), one_line_result=one_line,
                        result_sentences=[f"Vectors were built from {len(build)} build papers of split `{split_tag}`.",
                                          f"Diffs per variant (papers with a diff / skipped): {n_diffs}.",
                                          f"{len(vectors)} vector files were written (see norms.csv for the norm per layer)."])
    write_readme(run_dir, vectors, n_diffs, norms)
    print(f"done -> {run_dir}\nvectors: {sorted(vectors)}")
    return run_dir
