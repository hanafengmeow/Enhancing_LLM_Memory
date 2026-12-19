# format_changing

Prompt representation and raw-vs-chat continuation experiments across paper authorship (9,108 papers) and PopQA (14,267 rows via 13,068 distinct question texts). Design document: [docs/designdoc.md](docs/designdoc.md).

## Layout

| Folder | Purpose |
|---|---|
| `docs/designdoc.md` | Experiment design, hypotheses, prompt specs, and change log |
| `src/format_changing/common/` | SHA-256-verified inputs, few-shot examples, verbatim Track A and Track B prompt builders, BOS/stop-aware decoding, memory-safe `score_spans`, deterministic parsers, and config loaders |
| `src/format_changing/generate/` | Resumable, batch-by-batch sharded GPU generation pipeline and loaders |
| `src/format_changing/evaluate/` | Scoring, Greedy transitions, contrasts, stratification, block-bootstrap CIs, and CSV writers |
| `scripts/<step>/run.py` | Thin CLI entry points |
| `config/experiments/` | Experiment YAML configs for all 7 models (`qwen3-32b` first) |
| `jobs/` | Platform-neutral job specs for `scripts/cluster/submit.sh --job` |
| `data/inputs/` | Copied datasets and `manifest.csv` (SHA-256 checked) |
| `data/runs/` | Run folders written by code only |
| `tests/` | Mirrored offline CPU tests (tiny random Qwen3 model, no GPU) |

## Quick Commands

Smoke test (offline entry; run on cluster GPU via `gpu-jobs` only):

```bash
python format_changing/scripts/generate/run.py --exp generate_paper_qwen3_32b.yaml --limit 5
python format_changing/scripts/generate/run.py --exp generate_popqa_qwen3_32b.yaml --limit 200
```

Tests:

```bash
PYTHONPATH=src:core/src:format_changing/src .venv/bin/python -m pytest -q format_changing/tests tests/test_experiments.py tests/test_architecture.py
```
