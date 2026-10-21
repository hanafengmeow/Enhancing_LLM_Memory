"""E6 "recall states" (docs/discussions/analysis/README.md): inside the model, where do recalling a true name and
inventing a name differ, in the model's own open answers? A GPU run of its own: names.py picks the mixed answers
(a true author named AND a made-up name) and labels each name as the panel does, measure.py teacher-forces the answers
and reads the states (the hidden state per layer, every head's attention onto the title, the logit lens of the name's
first token) at the token before each name, its first and its last token; then, with no model (it reruns from the
stored files), labels.py relabels the stored names (a repeated true author, the half of a split name), probe.py holds
the classifiers (cross-validation grouped by paper), tables.py builds the AUC tables per subset of names with the
shuffled-label null of every maximum, run.py ties them together and report.py writes the run."""
