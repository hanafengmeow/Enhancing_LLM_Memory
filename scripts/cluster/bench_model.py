"""Speed test of the three model paths (docs/discussions/caa/plan_v3_code.md, section 9): seconds per
item for letter probabilities (multiple choice), greedy generation (open answer) and candidate scoring
(log p of author lists) at batch sizes 1, 8 and 32, after one untimed warm-up batch of each path, plus a
check that the batched path gives the same numbers as the unbatched one, on 50 real papers of
data/prepared/. Every prompt comes from the project code (authorship/questions/, llm/chat.py); this
file carries none.

    python scripts/cluster/bench_model.py [--model qwen3-32b] [--papers 50] [--batch-sizes 1 8 32]

The candidates are exactly what the gap stage and the steer score score per paper (stages/gap/candidates.py):
the 20 lists of data/prepared/candidates.jsonl (the true list and 19 real teams), each true author alone
as a first name, and an own first name (a stand-in here: the first name of the first false list, since
no filter run is read), so the candidate time is the real screen cost. Only while that file is not
built, the 4 lists of the multiple-choice item stand in, with a printed WARNING.
"""

import argparse
import time

from elm.stages.gap.candidates import candidate_texts


def stand_in_own_name(row: dict) -> str | None:
    """A first name to stand in for the model's own (the first name of the first false list), so the
    timing covers the own-name candidate the gap stage scores; None when the row has no false list."""
    lists = row.get("lists") or []
    return lists[1][0] if len(lists) > 1 and lists[1] else None


def candidate_lists(papers: list[dict], items: dict[str, dict], candidates: dict[str, dict]) -> tuple[list[list[str]], str]:
    """The candidate texts to score per paper and a line saying where they come from: the texts of
    ``candidates`` (data/prepared/candidates.jsonl) as stages/gap/candidates.py writes them (the lists,
    each true author alone, a stand-in own first name) when every paper has a row; else the 4 options of
    its multiple-choice ``item`` (a WARNING: the time then measures 4 lists, not the real set)."""
    missing = [p["paper_id"] for p in papers if p["paper_id"] not in candidates]
    if candidates and not missing:
        cands = [[t for _, _, t, _ in candidate_texts(candidates[p["paper_id"]], stand_in_own_name(candidates[p["paper_id"]]))]
                 for p in papers]
        n = sorted({len(c) for c in cands})
        return cands, (f"candidates: data/prepared/candidates.jsonl ({n[0] if len(n) == 1 else f'{n[0]}-{n[-1]}'} texts per paper: "
                       "the lists, each true author alone and a stand-in own first name, as the gap stage scores them)")
    why = "does not exist" if not candidates else f"lacks {len(missing)} of {len(papers)} papers"
    print(f"WARNING: data/prepared/candidates.jsonl {why}: the candidate time measures the 4 lists of the "
          "multiple-choice item, not the real 20 (build it with scripts/prepare/build_team_items.py)", flush=True)
    cands = [["; ".join(o) for o in items[p["paper_id"]]["options"]] for p in papers]
    return cands, "candidates: the 4 options of the multiple-choice item (FALLBACK, not the real screen cost)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="a config/models.yaml name (default: base.yaml model.default)")
    ap.add_argument("--papers", type=int, default=50, help="how many papers (the first N of data/prepared)")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32], help="prompts (or candidates) per batch")
    args = ap.parse_args()

    import torch  # noqa: E402  (after the arguments, so --help is instant)
    from elm.authorship.papers import load_candidate_papers
    from elm.authorship.questions import mc_question_text
    from elm.authorship.questions.mc4 import LETTERS4, mc_messages
    from elm.authorship.questions.open import open_messages
    from elm.common.config import load_config, model_spec
    from elm.llm.chat import render_chat
    from elm.llm.generation import generate_batch
    from elm.llm.loading import load_model
    from elm.llm.scoring import candidate_logprobs, continuation_logprobs, letter_probs_batch
    from elm.stages.prepare.results import load_candidates, load_mc_items

    cfg = load_config()
    spec = model_spec(args.model)
    mode = cfg["prepare"]["mc_modes"][0]
    items = load_mc_items([mode]).get(mode, {})
    papers = [p for p in load_candidate_papers(limit=args.papers) if p["paper_id"] in items]
    if not papers:
        raise SystemExit(f"no papers with a {mode} item in data/prepared/")
    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    def timed(fn):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        return out, time.perf_counter() - t

    print(f"gpu: {torch.cuda.get_device_name(0) if cuda else 'cpu'} | model: {spec['name']} ({spec['hf_id']}) | "
          f"papers: {len(papers)} | MC mode: {mode}", flush=True)
    (model, tok), load_s = timed(lambda: load_model(spec["hf_id"]))
    print(f"load: {load_s:.0f} s | gpu memory after load: "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if cuda else f"load: {load_s:.0f} s", flush=True)

    mc_prompts = [render_chat(tok, mc_messages(mc_question_text(mode, p, items[p["paper_id"]]["options"]))) for p in papers]
    open_prompts = [render_chat(tok, open_messages(p["title"], p["year"])) for p in papers]
    cands, cands_source = candidate_lists(papers, items, load_candidates())
    print(cands_source, flush=True)
    max_new = int(cfg["model"]["max_new_tokens"])
    b0 = max(args.batch_sizes)                                         # one warm-up batch of each path, not timed (kernels, allocator)
    letter_probs_batch(model, tok, mc_prompts[:b0], LETTERS4, batch_size=b0)
    generate_batch(model, tok, open_prompts[:b0], max_new, batch_size=b0)
    candidate_logprobs(model, tok, open_prompts[0], cands[0], batch_size=b0)
    print(f"warm-up done: one batch of {b0} of each path, not timed", flush=True)

    n, got, per_item = len(papers), {}, {}
    for b in args.batch_sizes:
        letters, s1 = timed(lambda: letter_probs_batch(model, tok, mc_prompts, LETTERS4, batch_size=b))
        answers, s2 = timed(lambda: generate_batch(model, tok, open_prompts, max_new, batch_size=b))
        scores, s3 = timed(lambda: [candidate_logprobs(model, tok, q, c, batch_size=b) for q, c in zip(open_prompts, cands)])
        got[b], per_item[b] = (letters, answers, scores), (s1 / n, s2 / n, s3 / n)
        print(f"batch {b:>2}: letters {s1 / n:.3f} s per question | generation {s2 / n:.2f} s per answer "
              f"({sum(a.n_tokens for a in answers) / n:.0f} new tokens on average) | "
              f"candidates {s3 / n:.3f} s per paper ({sum(map(len, cands)) / n:.1f} texts on average)", flush=True)

    b1, bmax = min(args.batch_sizes), max(args.batch_sizes)
    (l1, a1, _), (lb, ab, cb) = got[b1], got[bmax]
    d_letters = max(abs(p[L] - q[L]) for (p, _), (q, _) in zip(l1, lb) for L in LETTERS4)
    same_answers = sum(x.token_ids == y.token_ids for x, y in zip(a1, ab))
    plain = [continuation_logprobs(model, tok, q, c, batch_size=1) for q, c in zip(open_prompts, cands)]
    d_cands = max(abs(s.total - t[0]) for rows, ref in zip(cb, plain) for s, t in zip(rows, ref))
    mass = sum(sum(p.values()) for p, _ in l1) / n
    print(f"batched (batch {bmax}) = unbatched (batch {b1}) check on {n} papers: letter probabilities differ by at most "
          f"{d_letters:.2e}; {same_answers}/{n} answers have the same tokens; candidate log p (cached batch vs plain "
          f"single pass) differs by at most {d_cands:.2e}", flush=True)
    print(f"mean probability mass on A-D: {mass:.3f} (a low mass means the model does not answer with a letter)")
    all_papers = 9108
    print(f"estimates at batch {bmax}: measure = {all_papers} open answers {all_papers * per_item[bmax][1] / 3600:.1f} h "
          f"+ {all_papers} x 4 orders of letters {all_papers * 4 * per_item[bmax][0] / 3600:.1f} h; "
          f"gap = {all_papers} papers x candidates {all_papers * per_item[bmax][2] / 3600:.1f} h (plus load time per job)")


if __name__ == "__main__":
    main()
