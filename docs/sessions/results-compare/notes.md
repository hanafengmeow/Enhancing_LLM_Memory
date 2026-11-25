# results-compare: standing instructions

- 2026-11-25 (user, via session local_c7474e71): compare the results of every experiment side by side, on the same papers and the same metrics, so Hana sees which method did what.
- 2026-11-25: Step 1 is a read-only inventory (every run: split and part, papers, tune or test, controls, which statistics are in a run file and which only in a doc). Step 2: show the plan (comparisons, metrics, pairs that cannot be compared, file names and folder) and wait for her yes; no files beyond SESSIONS.md and this folder before then.
- 2026-11-25: metric names as decided 2026-11-18 (docs/decisions.md): recall = M/(M+U); Jaccard = 1 - HR2 = M/(M+U+H); also H, M per 100 papers, rescued/lost papers, rank among random directions, paired bootstrap CIs over author blocks as in CAA's tests.csv.
- 2026-11-25: every number traces to a run file; recomputing on the CPU (a run folder) only after her yes; never change a finished run or a split; no GPU jobs.
- 2026-11-25: replies in Chinese, full sentences, every term explained with an example, answer only what she asks.
- 2026-11-25 (user): gen-select has no tune or test part: it runs on all 9,108 papers and learns nothing from them (gen_select/docs/designdoc.md; its notes: "every setting reported, none picked", user 2026-10-27). In a comparison its rows are its answers on the same papers as the other methods, every setting listed, none picked by a rule; never propose a "choose on tune, confirm on test" step for it.
