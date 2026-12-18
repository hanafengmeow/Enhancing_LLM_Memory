# Selector V3-A <-> V3-B Contract Alignment (`selector_v3_1`)

Non-breaking compatibility layer: `selector_v3a` preserves all original A field names while also emitting
companion V3-B names so `selector_v3b` can adapt cleanly without breaking either branch.

| V3-A original | V3-B name | Notes |
|---|---|---|
| `schema_version` | `schema` | Alias accepted in validation; emitted as both keys where applicable. |
| `prompt_sha256` | `prompt_hashes` | Single SHA-256 string preserved; companion dict (`{'A': ...}` / `{'primary': ...}`) emitted. |
| `source_sha256` | `source_hashes` | Single SHA-256 string preserved; companion dict (`{'A': ...}` / `{'primary': ...}`) emitted. |
| `abstention` | `abstained` | V3-A keeps `signal_state='abstention'`, accepts `'abstained'`, emits `v3b_signal_state='abstained'`. |
| `score` | `a_score` | Alias accepted in validation; emitted as both keys where applicable. |
| `l_yes` | `a_l_yes` | Alias accepted in validation; emitted as both keys where applicable. |
| `l_no` | `a_l_no` | Alias accepted in validation; emitted as both keys where applicable. |
| `label_mass` | `a_label_mass` | Alias accepted in validation; emitted as both keys where applicable. |
| `candidates` | `frequency` | Alias accepted in validation; emitted as both keys where applicable. |
| `supporting_starts` | `support_starts` | Alias accepted in validation; emitted as both keys where applicable. |

## Shared Synthetic Fixtures (No Real Rows, No Local Paths)
- `fixtures_for_b.jsonl`: original 5 edge-case fixture items (backward compatible).
- `shared_bundle_fixtures.jsonl`: 8 V2-bundle-layout synthetic rows (`block_id` int, `gold: {'authors': [...]}`,
  both `support_starts` and `supporting_starts`) covering basic, empty pool, ties, `'none'` greedy, `>10` challengers,
  unmatched incumbent, missing span, and abstention.
- `shared_split_manifest.csv`: matching split manifest including 1 excluded `test` row (`sh-test-excluded`).
