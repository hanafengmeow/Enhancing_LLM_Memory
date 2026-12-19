"""format_changing generate step CLI: greedy generation and teacher-forced scoring for one or more cells.

    python format_changing/scripts/generate/run.py --exp generate_paper_qwen3_32b.yaml
        [--cell C | --cells C1,C2] [--shard I/N] [--limit N] [--tag T] [--accept-code-change REASON]
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment
from shared_core.common.shards import parse_shard

from format_changing.generate.pipeline import run_generate

EXPERIMENT = "format_changing"


def _parse_cells(cell: str | None, cells: str | None) -> list[str] | None:
    if cell and cells:
        raise SystemExit("pass either --cell or --cells, not both")
    if cell:
        return [cell.strip()]
    if cells:
        return [c.strip() for c in cells.split(",") if c.strip()]
    return None


def main(argv=None, model=None, tokenizer=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment YAML name in format_changing/config/experiments/ or path")
    ap.add_argument("--cell", default=None, help="single cell name to run")
    ap.add_argument("--cells", default=None, help="comma-separated list of cell names to run")
    ap.add_argument("--shard", metavar="I/N", default=None, help="shard I of N across selected items")
    ap.add_argument("--limit", type=int, default=None, help="limit items for smoke test (tag suffix -smokeN)")
    ap.add_argument("--tag", default=None, help="override base run tag")
    ap.add_argument("--accept-code-change", metavar="REASON", default=None,
                    help="continue a cut run across a code change; recorded in run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    return run_generate(
        a.exp,
        cells=_parse_cells(a.cell, a.cells),
        shard=parse_shard(a.shard) if a.shard else None,
        limit=a.limit,
        tag=a.tag,
        accept_code_change=a.accept_code_change,
        model=model,
        tokenizer=tokenizer,
    )


if __name__ == "__main__":
    main()
