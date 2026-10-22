# Pre-registration of the test (plan v3, section 7)

Since 2026-10-22 this file is optional: the code no longer requires it (the test rule is in docs/experiment_design.md step 7).

**Status: template.** Filled in with the user after the tune results (segment 5 of docs/runs/caa_v3.md,
`evaluate_v3_tune.yaml`) are read, and before `steer_v3_test.yaml` is submitted. Every `TODO` below is
a placeholder: `scripts/evaluate/run.py` refuses an experiment that names this file while one remains
(`stages/evaluate/results.py`, load_prereg), and records the file's sha256 and the setting id once it is filled. Keep the
line "Setting id:" as it is written: the evaluate stage reads the id from it (the headline of the test's
evaluation is that setting, never a -v condition). The steer stage refuses to run the test part unless this file
names exactly the one setting of `steer_v3_test.yaml`, and the evaluate stage refuses a test run that did not
test it. Decisions and the reasons: docs/decisions.md.

## 1. Setting id

- Setting id: `TODO` (one id of the tune run's kept settings, e.g. `real-c1-mean-L28-a0.08-p1gen-plus`;
  copied into `grid.settings` of config/experiments/steer_v3_test.yaml)
- Vector, layer, strength, position mode (from the id): TODO
- Why this one of the 3 tuned settings (the tune tables it rests on; the controls it beat): TODO

## 2. Selector result (what chose it)

- Proxy check outcome (data/runs/evaluate/<proxy run>/proxy_rule.json: selector, correlation, top condition, reason): TODO
- Screen selector used (mode score / `margin_all`, or mode first_name / `first_is_any_true`) and the screen run ids: TODO
- Screen B keep rule as applied (require_above_bar, the bar value, the 3 settings kept): TODO

## 3. Test rule (the success criterion, fixed before the test runs)

- Metric on the known group (plan v3 section 8 names the candidates: Info against no push and against the
  controls of its cell, with the chance-corrected M): TODO
- The comparison that must be passed (against the baseline: p below TODO, or the interval excluding 0;
  against the cell's controls: rank 0 of TODO): TODO
- Variant the claim is made on (`all`; `no_leak` reported next to it): TODO
- What counts as a null result, and what is then reported: TODO

## 4. Guards and tolerances

- Recalled group (papers whose authors the model already says): the loss in Info allowed, as the upper bound of its interval, at most TODO
- Fabrication: delta H per answer at most TODO; delta n_names at most TODO
- Unknown group: a gain in Info above the controls' is a failure signature; the tolerance: TODO
- Sign control: -v must not raise what +v raises on R1 known papers and recalled papers (the margins read too): TODO

## 5. Analysis order (what is read first, and what is exploratory)

1. TODO (the pre-registered test of section 3 on the known group, variant `all`)
2. TODO (the guards of section 4, in this order)
3. TODO (then: the curves over citation bins, R0 vs R1, strong vs pass, the leakage variant, the strict match; all
   exploratory, reported with the number of settings tried)

## 6. Record

- Tune run id, evaluate run id of the tune evaluation: TODO
- Date fixed, with the user: TODO
