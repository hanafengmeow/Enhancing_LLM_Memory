# recognize

The model recognises its own candidate names (scheme A: binary, scheme B: comparative) over one bound people pool;
raw rows only, nothing selected. Design: docs/discussions/codex/design/2026-12-16_name_selection_ab.md. Files and
columns: results.py (each run's README lists them).

    python starts_choice/scripts/recognize/run.py --exp recognize_binary_v1.yaml --model qwen3-32b --k 8 [--shard I/N] [--limit N]
