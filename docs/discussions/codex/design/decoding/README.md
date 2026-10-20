# The true name is likely but not generated

**Status:** Fact found 2026-10-19 (assistant); its reading is inferred, not checked. Nothing decided.

## Fact
`own_margin` (label run label/2026-10-18_qwen3-32b_v3, from the gap run) = log p(true first author as the first
name) - log p(the model's own first name), each summed over the name's tokens.

| Known papers (all parts) | Papers | own_margin > 0 | Median |
|---|---|---|---|
| no true name in the open answer | 5,120 | 36.8% | -2.25 |
| at least one true name | 540 | 42.8% | -0.11 |

Example: "Two Views of Belief" (1992, 313 citations), authors Joseph Y. Halpern, Ronald Fagin; the model wrote
"Gregory Provan; Peter Haugeland"; own_margin 3.01 (the true name about 20 times as likely as the one written).

## Reading (inferred)
Greedy decoding picks token by token: the first token of the true name may lose although the whole name is more
likely. Caveats: a longer name has more tokens and a lower total; only the first name position is compared.
Cheap check (no GPU, gap rows only): does the true first author lose already at the first token?
