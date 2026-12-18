"""Read-only dry-run CLI verifying all 8 missing Paper A build views and per-model semicolon token IDs."""

from __future__ import annotations

import argparse
import json

from experimental.selector_v3a import views

MISSING_8_CELLS = (
    ("qwen3-32b", 8), ("qwen3-32b", 16),
    ("qwen2.5-72b", 8), ("qwen2.5-72b", 16), ("qwen2.5-72b", 32),
    ("llama-3.3-70b", 8), ("llama-3.3-70b", 16), ("llama-3.3-70b", 32),
)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-data", required=True, help="read-only starts_choice/data directory")
    ap.add_argument("--split-manifest", required=True, help="canonical external split manifest CSV")
    ap.add_argument("--expected-sha256", default=None, help="expected manifest sha256")
    ap.add_argument("--cells", nargs="*", default=None, help="optional model:k pairs (default: 8 missing build views)")
    ap.add_argument("--max-papers", type=int, default=5, help="papers to sample per cell in dry-run")
    a = ap.parse_args(argv)
    targets = [(c.split(":")[0], int(c.split(":")[1])) for c in a.cells] if a.cells else list(MISSING_8_CELLS)
    reports = [
        views.dry_run_paper_cell(
            a.source_data, a.split_manifest, m, k,
            expected_manifest_sha256=a.expected_sha256, parts=("build",), max_papers=a.max_papers,
        )
        for m, k in targets
    ]
    print(json.dumps({"dry_run_only": True, "n_cells": len(reports), "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
