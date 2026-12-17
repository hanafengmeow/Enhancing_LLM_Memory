# recognize

Scheme A (binary) or B (comparative) recognition of every option of each PopQA text's pool, the merge run named by
the experiment file's pools table (design: docs/discussions/codex/design/2026-12-16_name_selection_ab.md). GPU;
raw rows only; read back by the select step through `results.load_scores`. Columns: results.py.

    python popqa/scripts/recognize/run.py --exp recognize_binary_v1.yaml --model qwen3-32b --k 8 [--limit 5] [--shard K/N]
