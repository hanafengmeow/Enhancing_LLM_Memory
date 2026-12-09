"""results.py of the sample step: every column is explained once and the run's README lists each of them."""

from popqa.sample.results import SAMPLE_COLUMNS, SAMPLES_FILE, run_readme


def test_the_readme_lists_every_column():
    card = {"run_id": "r", "status": "complete", "settings": {"n_texts": 3}, "expected": {"sample": 9}, "written": {"sample": 9}}
    text = run_readme(card)
    assert all(f"| {c} | {m} |" in text for c, m in SAMPLE_COLUMNS.items()) and SAMPLES_FILE in text
    assert {"text_id", "sample_index", "batch_seed", "token_logp", "end_logp"} <= set(SAMPLE_COLUMNS)
