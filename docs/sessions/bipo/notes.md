# bipo: standing instructions

This session runs the BiPO experiment (Cao et al. 2024, arXiv 2406.00045: a steering vector trained with a
bi-directional preference loss, model frozen) in bipo/; ITI later. Started by the coordinator on 2026-10-26; the user
leads, the session proposes and runs what the user approves. Each line: the instruction, then (date: source).

## Scope and code
- bipo/ is its own experiment folder at the root; it imports shared_core and itself only, never src/elm or CAA's stage
  code; never edit core/ or src/elm (2026-10-27/28: user, via the coordinator).
- Inputs are copied into bipo/data/inputs/ with manifest.csv (source, sha256) (2026-10-27: user).
- Data a GPU run writes goes to Hugging Face (hanafeng/elm-data), never into git; git keeps run.json, README and
  offsite.csv (2026-10-28: user).
- Code is written in the worktree .claude/worktrees/bipo (branch bipo), tests run with PYTHONPATH set to the
  worktree's src, core/src and bipo/src; commit only own paths, rebase on origin/main, `git push origin HEAD:main`
  (2026-10-28: user, via the coordinator).

## Design (the user's decisions)
- BiPO with gold pairs, not ScPO's vote-chosen pairs: what the votes pick is not known to be recall (2026-11-01).
- y+ = the true author list; y- = the model's own greedy Step 1 answer (filter/2026-10-15_qwen3-32b_v3-measure-a100)
  (decisions.md 2026-10-07; 2026-11-01).
- Two versions, one vector each: both lists verbatim, and both rewritten to "initial. surname" (2026-11-12: "可以都有").
- The pairs file comes from caa2/ (caa-next builds it for all 3,446 build papers); bipo copies it into
  bipo/data/inputs/, it never builds its own (2026-11-12: user, via the coordinator).
- Log p of a list = the sum over its tokens, end token included, as the original code (2026-11-01: "可以").
- The vector is added at every position, in training and at inference, as the original (2026-11-12: "我们也所有位置吧").
- No gradient check before training (2026-11-12: the user and the coordinator).
- Tests first: each test's expected value is computed independently (by hand, finite differences, the original code),
  each test must fail on a deliberately wrong version (mean instead of sum, no sign flip for d = -1, a vector at one
  position only), then the training code (2026-11-12: "你不能先写测试 case 确保测试 case没问题？", "可以").
- The faithfulness test runs the original authors' loss on a tiny model in the scratchpad, never in the repo
  (2026-11-12).
- Live training curves: W&B as the viewer, the run's own csv as the record (2026-11-12: the user prefers wandb); only
  the training numbers go to W&B: code, git state and system metrics off (2026-11-12: "我也是这么认为的").
- The run data (vectors, csv, jsonl) stay out of git, Hugging Face only: .gitignore lines added (2026-11-12: "加").
- M, H, HR2 are not computed during training; they come in the tune step with its controls (2026-11-12).
- Training papers: the known build papers only; it was the assistant's default, kept by the user (2026-11-13: "暂时不改
  保持现在这样"). A question from the user is not a request to change: answer it, change nothing.
- Tune: every push of strength m has the epoch-20 vector's length x m (the assistant's choice; user 2026-11-13: "咋还要我定").
- Extra layers 32, 16, 40 for the rewritten version only; the verbatim version gets none until its layer-24 and layer-52
  tune results exist (2026-11-13: "可以"). GPU order: the layer-24 rewritten chain, the other running trainings' chains,
  then the new layers (2026-11-13).
- Verbatim layers 32 and 40 (2026-11-13: the user's top priority), then 36, 44 and 48 (2026-11-13: "要"; submitted without a
  second confirmation in gpu-jobs' session: "不用确定 直接叫").
- More verbatim layers around 24, shallower and deeper, and the test part for every good tune setting (2026-11-14: "test 把
  tune 结果比较好的都跑吧 还有就是 24 层周围再试试？ 然后再浅层和深层都试试？？"); which layers and which rule of "good" are
  the assistant's (designdoc.md).
- Training curves are read in W&B itself, and every metric together, not the loss alone (2026-11-13: "你去 wb 看了数据了吗",
  "所有指标综合来看呢").
- BiPO results are reported as recall = 1 - HR2, as gen-select does, with figures (2026-11-16: "沿用 gen select 的 recall … bipo
  都用 recall 来汇报"). Slide figures follow gen-select's slide scripts (one panel per file, drawn near the size shown,
  sharp: the user found shrunk multi-panel figures blurry); read the other session's code or ask it, never guess (2026-11-16:
  "你们不要互相猜").
- A verbatim layer-24 vector trained on every build paper, run through train, tune and test, kept apart from the earlier
  runs in its own sub-folder, bipo/config/experiments/all_build/ and bipo/jobs/all_build/ (2026-11-17: "可以训练一个 24 层看下效果
  用不改写 直接完整跑完", "必须和之前的实验分开来 单独一个文件夹"; the sub-folder: the user's choice).
- Never raise the difference between GPU cards (2026-11-12: "我说了不用管卡的区别").

## Process
- Answer the user only in this session; then one line to the coordinator; never message other sessions directly
  (2026-10-28: user, via the coordinator).
- observations/: read the "Newest entries" table of observations/README.md before designing; write objective entries
  to interventions.md or internals.md plus one README row; commit only those (2026-11-01: user, via the coordinator).
- Done = full pytest on the commit, the commit range to the coordinator for code-review, gpu-jobs submits after the
  user's yes (2026-10-28: coordinator).
- Raise a risk only when our data show it or it changes the decision at hand (communication.md).
