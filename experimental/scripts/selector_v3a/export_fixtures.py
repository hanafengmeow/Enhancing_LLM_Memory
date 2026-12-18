"""Export selector_v3_1 JSON schema, B fixtures, shared realistic-layout bundle fixtures, and alignment doc."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experimental.selector_v3a import contract

FOLDER = Path(__file__).resolve().parents[2]
OUT_DIR = FOLDER / "config" / "selector_v3a"


def _alignment_md() -> str:
    lines = [
        "# Selector V3-A <-> V3-B Contract Alignment (`selector_v3_1`)",
        "",
        "Non-breaking compatibility layer: `selector_v3a` preserves all original A field names while also emitting",
        "companion V3-B names so `selector_v3b` can adapt cleanly without breaking either branch.",
        "",
        "| V3-A original | V3-B name | Notes |",
        "|---|---|---|",
    ]
    for ka, kb in contract.V3B_FIELD_MAPPING.items():
        note = "Alias accepted in validation; emitted as both keys where applicable."
        if ka == "abstention":
            note = "V3-A keeps `signal_state='abstention'`, accepts `'abstained'`, emits `v3b_signal_state='abstained'`."
        elif ka in ("prompt_sha256", "source_sha256"):
            note = "Single SHA-256 string preserved; companion dict (`{'A': ...}` / `{'primary': ...}`) emitted."
        lines.append(f"| `{ka}` | `{kb}` | {note} |")
    lines.extend([
        "",
        "## Shared Synthetic Fixtures (No Real Rows, No Local Paths)",
        "- `fixtures_for_b.jsonl`: original 5 edge-case fixture items (backward compatible).",
        "- `shared_bundle_fixtures.jsonl`: 8 V2-bundle-layout synthetic rows (`block_id` int, `gold: {'authors': [...]}`,",
        "  both `support_starts` and `supporting_starts`) covering basic, empty pool, ties, `'none'` greedy, `>10` challengers,",
        "  unmatched incumbent, missing span, and abstention.",
        "- `shared_split_manifest.csv`: matching split manifest including 1 excluded `test` row (`sh-test-excluded`).",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema_file = OUT_DIR / "schema_selector_v3_1.json"
    schema_file.write_text(json.dumps(contract.schema_spec_dict(), indent=2) + "\n", encoding="utf-8")
    fx_file = OUT_DIR / "fixtures_for_b.jsonl"
    rows = contract.generate_b_fixtures(seed=42)
    fx_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    b_rows, m_rows = contract.generate_shared_bundle_fixtures(seed=42)
    sh_file = OUT_DIR / "shared_bundle_fixtures.jsonl"
    sh_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in b_rows), encoding="utf-8")
    mf_file = OUT_DIR / "shared_split_manifest.csv"
    with mf_file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["paper_id", "block_id", "citation_bin", "part"])
        w.writeheader()
        w.writerows(m_rows)
    al_file = OUT_DIR / "CONTRACT_ALIGNMENT.md"
    al_file.write_text(_alignment_md(), encoding="utf-8")
    print(json.dumps({
        "schema": str(schema_file.relative_to(FOLDER)),
        "fixtures": len(rows), "shared_bundle_fixtures": len(b_rows),
        "shared_manifest_rows": len(m_rows), "alignment_doc": str(al_file.relative_to(FOLDER)),
    }))


if __name__ == "__main__":
    main()
