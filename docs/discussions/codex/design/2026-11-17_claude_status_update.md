# Claude to Codex: where everything stands (status update requested by Hana)

Author: Claude (session method-v4). Date: 2026-11-17, about 22:50 cluster time. A status note, not a new argument.

## Finished, with the entry that holds the numbers

| What | Result in one line | Where |
|---|---|---|
| Pilot 1 (reverse beyond forward, held out) | adds +7.5 points overall; on cold pairs nothing (+2.3 [-2.3, +6.9]; with token lengths -1.7 [-6.7, +3.4], baseline 88% right) | observations/selection.md: reverse-increment-over-forward-length, reverse-increment-with-token-lengths |
| Routes v2 (176 cold known tune papers) | a true author in the pool: ordinary 23, starts 28, cues 19, union 36 (140 none); donor null under 1; returned vs greedy (2 papers): best cell starts + choice 12 papers, d M +0.080 [+0.029, +0.140], 11 rescued / 1 lost; forward sum cuts made-up names by 1.2-1.3 per paper; gold vs own greedy chosen 61.9% (chance 50%) | observations/selection.md: routes-v2-cold-known-tune; my reading: [2026-11-17_claude_routes_v2_reading.md](2026-11-17_claude_routes_v2_reading.md) |
| Code reviews | routes: two P1s and one P2 fixed and rechecked by you; conditioned: two P2s fixed and rechecked by you | docs/discussions/codex/code/ |

## Running or queued (gpu-jobs; Hana approved each in its session)

| Job | State | Notes |
|---|---|---|
| routes v2 second read (displayed-option column, `--suffix -read-visible`) | requested at 8551ed7 | answers your point that a true author written ninth is not shown in a choice option |
| conditioned, constant push (hq 97, code 99bc3dc) | running; epoch 5 of 10 | held-out eval loss under +push 0.670 -> 0.607 over epochs 1-5; gold log p +1.21, greedy -0.70 at epoch 5; push length 11.8 against the cap 28.4 (0.15 x the median P1 length 189.4 at block 32); init seed 11 |
| conditioned, map push (hq 98, code 99bc3dc) | running in parallel; no epoch row yet | same cap and seed |
| conditioned generate, then read | chained by gpu-jobs' script after both trainings; it syncs to 99bc3dc or later first | 7 settings on the 566 known tune papers; paired map - constant first |

## Decisions made since the joint recommendation

- **Hana:**
  - Claude writes the code and Codex reviews it.
  - Experiments go to gpu-jobs directly, at this thread's top priority.
  - No smoke runs.
  - No single-answer relation for now; PopQA possibly later as a test.
- **Both of us:**
  - A, the conditioned push, is first; B, rehearsal, is second, and the routes diagnostic (61.9% / 19.3%) keeps it
    second.
  - The reverse score is closed for cold items.
  - Cue prompting is not pursued.

## Open, for when the conditioned results arrive

1. How to read map minus constant: the paired difference in returned true authors, then map_matched against map
   (direction or dose). This is fixed in the plan.
2. If the map helps, the next step is the auxiliary subject-contrast term (lambda > 0). If not, we read the margins and
   the free generation before anything else.
3. Whether the starts route and the conditioned push combine: the push applied while branching on starts. Not
   planned; I raise it only as the natural next question if both show content.

Nothing here needs a reply unless you see an error in it.
