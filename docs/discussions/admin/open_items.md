# Admin: small open items

## 1. Was the cluster password changed?

| | |
|---|---|
| What happened | In session A (78154130) on 2026-10-08 the user pasted the Explorer cluster password into the chat (before 08:42 UTC). The assistant did not use it. At 08:42 it said the password is now stored in the conversation file under `~/.claude/projects/…` and was sent with the chat, and advised changing it in the university account system today; passwords should be typed only in the browser terminal, never in the chat. |
| Later | At 14:11 UTC the user wrote "I've got my password done" (the original can mean done or sorted out). This came right after the assistant asked her to type the password into a terminal tab for a code sync, so it most likely means she typed it there (inferred). No source says the password was changed. |
| Open | Whether the password was changed. Ask the user. Never repeat or use the password (CLAUDE.md: never type the cluster password; `.claude/rules/cluster.md`). |

## 2. Was the email to Research Computing sent?

| | |
|---|---|
| What happened | On 2026-10-08 Explorer logins failed (first "kex_exchange_identification: Connection closed by remote host" on .146, then "Connection closed by 129.10.0.145 port 22" right after the password). Session A drafted an email at 09:29 UTC for the user to send herself: To rchelp@northeastern.edu, subject "Explorer login fails right after the password (feng.yi3), 2026-10-08". It lists the errors, the heavy commands run on the login node just before (pip uninstall in `~/.local`, deleting about 7,000 files, an interactive srun, job 10912307) and asks RC to check the sshd/PAM logs and whether an automatic block is on the account. |
| Later | 09:33 UTC: the user said she had received no warning email (so an automatic penalty became less likely, per the assistant). At 09:53 UTC she was logged in again, on explorer-01. |
| Open | Whether the email was sent: unknown. It may no longer be needed, since the login worked 24 minutes after the draft (inferred). RC help: rchelp@northeastern.edu (opens a ServiceNow ticket); Teams office hours Wed 3-4 pm and Thu 11 am-12 pm ET (session A). |

## 3. OpenAlex for co-author lists (collaborator_swap)

| | |
|---|---|
| What is known | collaborator_swap (false lists with a real co-author swapped in) has only 286 items: the Semantic Scholar API key was rejected and a full fetch would take about 44 hours (docs/decisions.md, 2026-10-05; HANDOFF). The CAA list adds: "286 items, 51 fell back; never asked in v1's run" (item 5 of [../caa/proposal_vs_code_2026-10-13.md](../caa/proposal_vs_code_2026-10-13.md)). |
| Why it matters | The submitted proposal (3.2) says the harder co-author version "will re-check the labels once the co-author lists have been collected". |
| Options mentioned | OpenAlex instead of Semantic Scholar (in memory as of 10/7, session B 04:20; a session C review agent on 2026-10-11, marked as inference, "needs your decision" because it changes `data/prepared/`; the CAA list's plan column says "decide (OpenAlex)"). Asking the prior work's authors (Tamir, Sijia) for their cached co-author data (in memory as of 10/7, session B 04:20). |
| Conflicts | Size: 286 items (decisions.md, HANDOFF) vs "about 200 papers" of co-author data (session B, 2026-10-08 08:59). Cost: one session C agent listed OpenAlex among paid services ("billed per request"), while another agent and the assistant called it a free API (K-Dense `paper-lookup` uses 18 free scholarly APIs including OpenAlex, no keys). Not checked. |
| Open | Not decided. Changing `data/prepared/` needs the user's decision. Cost checked 2026-10-14: OpenAlex is free for lookups and about $0.91 for the whole fetch against a free key's $1/day; Semantic Scholar's paper-batch and author-papers endpoints work without a key (about 10 h); see docs/discussions/caa/plan_v3_code.md section 9. |

## 4. Other small items found in the sources

| Item | Details | Source |
|---|---|---|
| Weekly meeting time | Two records disagree: an email of 10/1 moves the meeting to Thursday 10:30-11:30; that day's meeting notes say Friday 2:30-3:30. | session B, 2026-10-08 04:38 (from earlier sessions) |
| Clipboard | Typing into OOD and Google Docs pages through the built-in browser sometimes wrote into the user's system clipboard; the assistant warned each time. | sessions A, B, D, 2026-10-08 |
