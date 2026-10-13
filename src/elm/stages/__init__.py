"""The pipeline stages, one folder each: prepare (Step 0) -> filter (Step 1) -> split -> gap (Step 1.5)
-> vectors (Step 2) -> steer (Step 3). A stage reads another stage's output only through its results.py."""
