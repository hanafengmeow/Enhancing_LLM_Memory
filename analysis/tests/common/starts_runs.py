"""Hand-written runs of starts_choice for the score and final_answer tests (the ``starts`` fixture of conftest.py): the
input file of six made-up papers, choose shards of the names question and of the list question, a lists run, a people
run, starts answer runs, and a final_answer labels run, each with the run.json its loader checks. No model runs.

The papers (PAPERS): id, citation bin, author block, group, part, true authors, the stored greedy answer and its
finish reason. p1 and p2 share an author block. Shard k of n holds the papers k-1, k-1+n, ... of that order."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from shared_core.common.files import sha256_file

PAPERS = [
    ("p1", "0-2", 1, "known", "tune", ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"], "Zed Nobody; Ann Lee; Zed Nobody", "stop"),
    ("p2", "0-2", 1, "known", "tune", ["Eve Stone"], "Max Other", "stop"),
    ("p3", "33-64", 3, "known", "test", ["Flo Ward", "Gus Hill"], "Flo Ward; Gus Hill", "stop"),
    ("p4", "0-2", 4, "unknown", "test", ["Hal Young"], "I cannot provide the authors of this paper.", "stop"),
    ("p5", "4097+", 5, "recalled", "test", ["Ivy Chen", "Jo Kim"], "Ivy Chen; Jo Kim; Ka", "length"),
    ("p6", "33-64", 6, "notsure", "tune", ["Kay Moss"], "Lou Reed", "stop"),
]
IDS = [p[0] for p in PAPERS]
INPUT = "papers_all.jsonl"


class Starts:
    def __init__(self, root: Path):
        self.root = root                                     # holds analysis/ and starts_choice/
        self.folder = root / "starts_choice"
        self.inputs = self.folder / "data" / "inputs"
        self.inputs.mkdir(parents=True)
        rows = [{"paper_id": pid, "title": f"Title of {pid}", "year": 2000, "field": "mathematics", "citation_bin": b, "block_id": blk,
                 "group": g, "part": part, "question": f"Q {pid}", "greedy_text": text, "greedy_finish": fin, "ordinary_samples": [],
                 "gold": {"authors": authors}} for pid, b, blk, g, part, authors, text, fin in PAPERS]
        (self.inputs / INPUT).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        self.sha = [sha256_file(self.inputs / INPUT)]

    def _run(self, folder: Path, step: str, name: str, card: dict, files: dict[str, list[dict]]) -> str:
        d = folder / "data" / "runs" / step / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": "complete", **card}), encoding="utf-8")
        for file, rows in files.items():
            if file.endswith(".gz"):
                with gzip.open(d / file, "wt", encoding="utf-8") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
            else:
                (d / file).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return f"{step}/{name}"

    def choose(self, tag: str, n_shards: int, answers: dict[str, list], options_step: str, options_run: str, model="qwen3-32b",
               date="2026-12-09", skip=(), status="complete", shown: dict | None = None, sha=None) -> list[str]:
        """The shard runs of a choose tag. ``answers``: {paper: [the reply of each order: text, or (text, finish
        reason)]}; a paper without an entry was not asked. ``shown``: {paper: the options shown in order 0} (the later
        orders rotate them; default: as many options as orders). ``skip``: shard numbers left out."""
        refs = []
        for k in range(1, n_shards + 1):
            if k in skip:
                continue
            mine = IDS[k - 1::n_shards]
            rows = []
            for pid in mine:
                replies = answers.get(pid, [])
                base = (shown or {}).get(pid, list(range(1, len(replies) + 1)))
                for order, reply in enumerate(replies):
                    text, fin = reply if isinstance(reply, tuple) else (reply, "stop")
                    shift = (order * len(base)) // len(replies)
                    rows.append({"paper_id": pid, "order": order, "shift": shift, "shown": base[shift:] + base[:shift],
                                 "n_options": len(base), "generated_text": text, "finish_reason": fin, "n_tokens": 3,
                                 "token_ids": [7] * 512, "token_logps": [-0.5] * 512, "end_logp": -0.1, "prompt_tokens": 100})
            asked = {r["paper_id"] for r in rows}
            n_orders = max((len(answers.get(pid, [])) for pid in IDS), default=1)
            card = {"status": status,
                    "settings": {"model": model, "options_step": options_step, "options_tag": "o", "options_run": options_run,
                                 "n_orders": n_orders, "papers_sha256": sha or self.sha, "first_words": [],
                                 "shard": {"k": k, "n": n_shards}, "n_papers": len(mine)},
                    "written": {"questions": len(rows), "papers": len(asked), "papers_not_asked": len(mine) - len(asked)}}
            name = f"{date}_{model}_{tag}" + (f"-s{k}of{n_shards}" if n_shards > 1 else "")
            refs.append(self._run(self.folder, "choose", name, card, {"questions.jsonl.gz": rows} if status == "complete" else {}))
        return refs

    def lists(self, tag: str, options: dict[str, list[list[str]]], model="qwen3-32b", answer_runs=None, sha=None) -> str:
        """A lists run: ``options`` {paper: [the names of option 1, of option 2, ...]}."""
        rows = [{"paper_id": pid, "option": i, "text": ", ".join(names), "names": names, "people": list(range(len(names))),
                 "members": [i - 1], "shown": i - 1, "repeats_removed": 0, "flags": []}
                for pid, opts in options.items() for i, names in enumerate(opts, start=1)]
        card = {"settings": {"model": model, "answer_tag": "s", "shards": 2, "answer_runs": answer_runs, "n_papers": len(IDS)},
                "inputs": [{"file": f"starts_choice/data/inputs/{INPUT}", "sha256": (sha or self.sha)[0]}],
                "written": {"options": len(rows), "papers_with_options": len(options)}}
        return self._run(self.folder, "lists", f"2026-12-09_{model}_{tag}", card, {"options.jsonl.gz": rows})

    def people(self, tag: str, lists_run: str, model="qwen3-32b", sha=None) -> str:
        card = {"settings": {"model": model, "lists_run": lists_run, "n_papers": len(IDS)},
                "inputs": [{"file": f"starts_choice/data/inputs/{INPUT}", "sha256": (sha or self.sha)[0]}]}
        return self._run(self.folder, "people", f"2026-12-09_{model}_{tag}", card, {})

    def answer_runs(self, tag: str, greedy: dict[str, tuple[str, str]], model="qwen2.5-72b", rank=1, sha=None) -> list[str]:
        """Two shards of the starts pool: candidate 0 of a paper is ``greedy[paper]`` (text, finish reason) with a start
        of ``rank``, candidates 1 and 2 are other answers; every row carries token lists."""
        refs = []
        for k in (1, 2):
            mine = IDS[k - 1::2]
            rows = [{"paper_id": pid, "pool": "starts", "candidate": i, "text": text, "finish_reason": fin,
                     "start": {"token_id": 100 + i, "text": "x", "logp": -1.0, "rank": rank if i == 0 else i + 1},
                     "token_ids": [7] * 64, "token_logps": [-0.5] * 64}
                    for pid in mine for i, (text, fin) in enumerate([greedy[pid], ("Quin Wrong", "stop"), ("Ann Lee", "stop")])]
            card = {"settings": {"model": model, "pool": "starts", "n_candidates": 3, "papers_sha256": sha or self.sha,
                                 "shard": {"k": k, "n": 2}, "n_papers": len(mine)},
                    "written": {"papers": len(mine), "candidates": len(rows)}}
            refs.append(self._run(self.folder, "answer", f"2026-12-08_{model}_{tag}-s{k}of2", card, {"candidates.jsonl.gz": rows}))
        return refs

    def labels(self, tag: str, labels: list[dict], model="qwen3-32b", choose_tag="n", shards=3, date="2026-12-14", **settings) -> str:
        """A final_answer run in analysis/: ``labels`` are its rows (analysis.final_answer.results.LABEL_COLUMNS)."""
        from analysis.common.replies import SCOPE_RULE
        card = {"settings": {"model": model, "folder": "starts_choice", "choose_tag": choose_tag, "shards": shards, "scope_rule": SCOPE_RULE,
                             **settings}, "written": {"labels": len(labels)}}
        return self._run(self.root / "analysis", "final_answer", f"{date}_{model}_{tag}", card, {"labels.jsonl": labels})


def label(pid: str, order: int, text: str, final, cut_before_final=False, finish_reason="stop") -> dict:
    """The labels.jsonl row of a reply ``text`` as a reader labelled it."""
    from analysis.common.replies import paragraphs, text_sha256
    return {"paper_id": pid, "order": order, "finish_reason": finish_reason, "n_paragraphs": len(paragraphs(text)),
            "text_sha256": text_sha256(text), "final": final, "cut_before_final": cut_before_final}
