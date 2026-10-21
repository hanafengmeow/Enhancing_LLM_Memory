"""E6 "recall states" (docs/discussions/analysis/README.md): inside the model, where do recalling a true name and
inventing a name differ, in the model's own open answers? A GPU run of its own: names.py picks the mixed answers
(a true author named AND a made-up name) and labels each name, measure.py teacher-forces the answers and reads the
states (the hidden state per layer, every head's attention onto the title, the logit lens of the name's first token)
at the token before each name, its first and its last token, probe.py separates true from made-up names per layer
under cross-validation grouped by paper (no model: it reruns from the stored files), run.py ties them together
and report.py writes the run."""
