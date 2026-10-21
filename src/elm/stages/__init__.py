"""The pipeline stages, one folder each: prepare (Step 0) -> filter (Step 1) -> label -> split -> gap (Step 1.5)
-> vectors (Step 2) -> steer (Step 3) -> evaluate (Step 4); the side stage analysis reads any finished run and is not
a step. A stage reads another stage's output only through its results.py."""
