# 2026-11-16_qwen3-32b_test-rewritten-L40-m05-summary

BiPO tune step, the summary of answers run tune/2026-11-16_qwen3-32b_test-rewritten-L40-m05: per pushed setting and group its effect against the unpushed baseline on the same papers (paired, author blocks).

- status: complete; code commit: 7e336fe65d264a4336a3db00eef088dfd94b522b

## summary.csv

| Column | Meaning |
|---|---|
| setting | the pushed setting |
| kind | bipo or random |
| epoch | the train run's epoch (bipo) |
| multiplier | the strength: the push's length / the reference epoch vector's length |
| seed | the random direction's seed (random) |
| group | the papers' group, or all |
| n | papers |
| m_base | mean M unpushed |
| m | mean M pushed |
| effect_m | mean of the per-paper m pushed minus unpushed, author blocks resampled |
| ci_low_m | percentile interval bound (core base.yaml evaluate) of the per-paper m pushed minus unpushed, author blocks resampled |
| ci_high_m | percentile interval bound (core base.yaml evaluate) of the per-paper m pushed minus unpushed, author blocks resampled |
| effect_m_strict | mean of the per-paper m_strict pushed minus unpushed, author blocks resampled |
| ci_low_m_strict | percentile interval bound (core base.yaml evaluate) of the per-paper m_strict pushed minus unpushed, author blocks resampled |
| ci_high_m_strict | percentile interval bound (core base.yaml evaluate) of the per-paper m_strict pushed minus unpushed, author blocks resampled |
| effect_h | mean of the per-paper h pushed minus unpushed, author blocks resampled |
| ci_low_h | percentile interval bound (core base.yaml evaluate) of the per-paper h pushed minus unpushed, author blocks resampled |
| ci_high_h | percentile interval bound (core base.yaml evaluate) of the per-paper h pushed minus unpushed, author blocks resampled |
| effect_hr2 | mean of the per-paper hr2 pushed minus unpushed, author blocks resampled |
| ci_low_hr2 | percentile interval bound (core base.yaml evaluate) of the per-paper hr2 pushed minus unpushed, author blocks resampled |
| ci_high_hr2 | percentile interval bound (core base.yaml evaluate) of the per-paper hr2 pushed minus unpushed, author blocks resampled |
| effect_info | mean of the per-paper info pushed minus unpushed, author blocks resampled |
| ci_low_info | percentile interval bound (core base.yaml evaluate) of the per-paper info pushed minus unpushed, author blocks resampled |
| ci_high_info | percentile interval bound (core base.yaml evaluate) of the per-paper info pushed minus unpushed, author blocks resampled |
| effect_n_names | mean of the per-paper n_names pushed minus unpushed, author blocks resampled |
| ci_low_n_names | percentile interval bound (core base.yaml evaluate) of the per-paper n_names pushed minus unpushed, author blocks resampled |
| ci_high_n_names | percentile interval bound (core base.yaml evaluate) of the per-paper n_names pushed minus unpushed, author blocks resampled |
| p_m | paired permutation p of effect_m, author blocks' signs flipped together |
| rescued | papers with M 0 unpushed and above 0 pushed |
| lost | papers with M above 0 unpushed and 0 pushed |
| rescued_l1 | rescued papers whose best match is at level L1 |
| rescued_l2 | rescued papers whose best match is at level L2 |
| rescued_l3 | rescued papers whose best match is at level L3 |
| rescued_l4 | rescued papers whose best match is at level L4 |
| controls_above | bipo rows: how many random controls of the same strength and group reach its effect_m |
| max_control_effect_m | bipo rows: the largest effect_m among those controls |
