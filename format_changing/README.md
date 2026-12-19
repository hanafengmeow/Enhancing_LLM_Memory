# format_changing

Prompt representation and raw-vs-chat continuation experiments across paper authorship (9,108 papers) and PopQA (14,267 rows via 13,068 distinct question texts). Design document: [docs/designdoc.md](docs/designdoc.md).

## Layout

| Folder | Purpose |
|---|---|
| `docs/designdoc.md` | Experiment design, hypotheses, prompt specs, and change log |
| `src/format_changing/common/` | SHA-256-verified inputs, few-shot examples, verbatim Track A and Track B prompt builders, BOS/stop-aware decoding, memory-safe `score_spans`, deterministic parsers, and config loaders |
| `src/format_changing/generate/` | Resumable, batch-by-batch sharded GPU generation pipeline, deep row/shard/manifest validator, and loaders |
| `src/format_changing/evaluate/` | CPU scoring, Greedy transitions, contrasts, stratification, block-bootstrap CIs, external reconciliation, and CSV tables |
| `scripts/generate/run.py` | Thin CLI for generation (`--exp`, `--cell`, `--cells`, `--shard`, `--limit`, `--tag`, `--accept-code-change`) |
| `scripts/evaluate/run.py` | Thin CLI for evaluation (`--exp`) |
| `config/experiments/` | 34 YAML configs covering all 7 models (`qwen3-32b` first), PopQA Track A diagnostics, and cross-model aggregation |
| `jobs/` | 64 platform-neutral job specs for `scripts/cluster/submit.sh --job` (smoke, smoke32, full, and CPU evaluate) |
| `data/inputs/` | Copied datasets and `manifest.csv` (SHA-256 checked) |
| `data/runs/` | Run folders written by code only |
| `tests/` | Mirrored offline CPU tests (tiny random Qwen3 model, no GPU) |

## Seven Supported Models (Stage 1 `qwen3-32b` First)

| Stage | Model key | Batch size (`generate` / `score`) | Paper YAML | PopQA YAML |
|---|---|---:|---|---|
| Stage 1 | `qwen3-32b` | 32 / 32 | `generate_paper_qwen3_32b.yaml` | `generate_popqa_qwen3_32b.yaml` |
| Stage 2.1 | `llama-3.1-8b` | 64 / 64 | `generate_paper_llama_3_1_8b.yaml` | `generate_popqa_llama_3_1_8b.yaml` |
| Stage 2.2 | `qwen3-14b` | 32 / 32 | `generate_paper_qwen3_14b.yaml` | `generate_popqa_qwen3_14b.yaml` |
| Stage 2.3 | `mistral-small-3.2-24b` | 32 / 32 | `generate_paper_mistral_small_3_2_24b.yaml` | `generate_popqa_mistral_small_3_2_24b.yaml` |
| Stage 2.4 | `olmo-3.1-32b` | 32 / 32 | `generate_paper_olmo_3_1_32b.yaml` | `generate_popqa_olmo_3_1_32b.yaml` |
| Stage 2.5 | `llama-3.3-70b` | 16 / 16 | `generate_paper_llama_3_3_70b.yaml` | `generate_popqa_llama_3_3_70b.yaml` |
| Stage 2.6 | `qwen2.5-72b` | 16 / 16 | `generate_paper_qwen2_5_72b.yaml` | `generate_popqa_qwen2_5_72b.yaml` |

## Commands

Smoke tests (cluster GPU via `gpu-jobs` only; `smoke32` checks full Paper batch size):

```bash
python format_changing/scripts/generate/run.py --exp generate_paper_qwen3_32b.yaml --limit 5
python format_changing/scripts/generate/run.py --exp generate_paper_qwen3_32b.yaml --limit 32
python format_changing/scripts/generate/run.py --exp generate_popqa_qwen3_32b.yaml --limit 200
python format_changing/scripts/generate/run.py --exp generate_popqa_diag_qwen3_32b.yaml --limit 200
python format_changing/scripts/generate/run.py --exp generate_popqa_diag_author_qwen3_32b.yaml --limit 200
```

CPU evaluation:

```bash
python format_changing/scripts/evaluate/run.py --exp evaluate_paper_qwen3_32b.yaml
python format_changing/scripts/evaluate/run.py --exp evaluate_popqa_qwen3_32b.yaml
python format_changing/scripts/evaluate/run.py --exp evaluate_popqa_diag_qwen3_32b.yaml
python format_changing/scripts/evaluate/run.py --exp evaluate_popqa_diag_author_qwen3_32b.yaml
```

Note: 70B/72B models require `2x H200` (`submit.sh --hq --gpus 2`) or `1x AICR B200` (`submit.sh --platform aicr --gpu b200`). Run `.jsonl`/`.jsonl.gz` outputs are ignored via `format_changing/.gitignore` without modifying the root `.gitignore`.

Offline tests:

```bash
PYTHONPATH=src:core/src:format_changing/src .venv/bin/python -m pytest -q format_changing/tests tests/test_experiments.py tests/test_architecture.py
```
