"""Export selector_v3_1 JSON schema and deterministic synthetic fixtures for V3-B."""

from __future__ import annotations

import json
from pathlib import Path

from experimental.selector_v3a import contract

FOLDER = Path(__file__).resolve().parents[2]
OUT_DIR = FOLDER / "config" / "selector_v3a"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema_file = OUT_DIR / "schema_selector_v3_1.json"
    schema_file.write_text(json.dumps(contract.schema_spec_dict(), indent=2) + "\n", encoding="utf-8")
    fx_file = OUT_DIR / "fixtures_for_b.jsonl"
    rows = contract.generate_b_fixtures(seed=42)
    fx_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"schema": str(schema_file.relative_to(FOLDER)), "fixtures": str(fx_file.relative_to(FOLDER)), "n_fixtures": len(rows)}))


if __name__ == "__main__":
    main()
