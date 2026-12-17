# gpu-jobs reflection, 2026-12-17: how to get cards fast (written at the user's request)

The user asked for the placement strategy that made AICR fast before to be written down, after I placed the 72B/70B
recognition runs on b200-fullnode and b200-batch only and the cards did not come. It adds to the checklist of
reflection_2026-12-16.md (item 3), which already said this and which I did not reread on 12-17.

## What the records show (sacct on AICR, read 2026-12-17)
| Partition | Workers submitted 12-16 17:00 (Llama 3.3 70B) | Started after | Note |
|---|---|---|---|
| b200-devel | 4 | 21 and 40 min (2 started; devel allows 2 GPUs and 4 running jobs per user) | up to 4 h a job |
| b200-batch | 5 | 1.5 to 1.8 h (3 started) | up to 24 h; on 12-17 a new single card was estimated for 12-27 |
| preemptable | 6 | started, later preempted and requeued (s17, s19 left stale run claims) | no per-user cap, lowest priority |
| b200-fullnode | (not used that night) | on 12-17 an 8-card node was estimated for the same day, then slipped from 10:49 to 16:23 | PriorityTier 11, preempts preemptable |
`sbatch --test-only` estimates run long: a devel job estimated for the next day started at once (memory note of 12-07).

## The strategy (AICR, 70B/72B only)
1. Submit the hq tasks first, then workers to every B200 partition at once: 2 on b200-devel, 4 on preemptable, a few
   on b200-batch, and one b200-fullnode worker (8 cards, `gpus/nvidia=[0..7]`, `vram=sum(1432)`) when the work is
   more than about 50 card-hours. Whichever starts first runs the tasks; never wait for one queue.
2. Do not trust one estimate; check `squeue --start` again after the next scheduler pass.
3. Preemptable: a preempted worker can leave the task's run claim behind, and the restart fails with
   RunClaimedError. When a task fails that way: check that no copy runs anywhere, remove the stale claim, resubmit
   once; the run resumes from its written batches.
4. Workers follow tasks: when no task of a card type waits, cancel that card type's pending workers.

## The same idea on Explorer (H200, everything but 70B/72B)
Use every partition at once, half the workers on each account (cs5180.202710-staff and cs7980.202710): gpu (8 h,
4 running per user), gpu-short (2 h, 2), gpu-interactive (2 h, 2), sharing (1 h, 2). The user first said "5180 first";
after a day of 5180-only workers its fairshare fell below 7980's (0.096 vs 0.208; a gpu card estimated 12-18 22:05
on 5180 vs 12-17 18:34 on 7980), and the user then said to queue both accounts together. The per-user caps hold
across both accounts, so the split changes which job starts first, not how many run. Workers expire; keep them topped up by a refill loop
(on 12-17 four 8-hour workers expired at 11:55 and nothing replaced them until I looked).

## Wrong on 12-17, for the record
- Placed the 72B/70B full runs on b200-fullnode and b200-batch only; devel and preemptable were added only after the
  user asked to look at the old records.
- Let Explorer's 8-hour workers lapse without a refill.
