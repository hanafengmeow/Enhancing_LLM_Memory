# Draft e-mail to Research Computing (rchelp@northeastern.edu): the epilog kills a user's other jobs

**Status (2026-10-18):** draft for the user to send (proposed, assistant). Nothing sent.

Subject: Epilog 00-slurm.epilog.clean.sh kills a user's other running jobs on the same node

Hello,

On Explorer, when one of my jobs ends on a node, my other job running on the same node is killed. On 2026-10-18,
jobs 11183262 and 11183264 (account cs7980.202710, partition gpu, node d1028) ran side by side; 11183262 ended at
07:23:30 and 11183264 was killed at 07:23:31 (State FAILED, ExitCode 0:9, its batch step CANCELLED, MaxRSS 1.3 GB,
far below its 48 GB request).

The epilog /etc/slurm/epilog.d/00-slurm.epilog.clean.sh looks for the user's other jobs with

    squeue --noheader --format=%A --user=$SLURM_JOB_UID --node=localhost

and, when it finds none, runs `pkill -KILL -U $SLURM_JOB_UID`. `--node=localhost` does not match a node name: on a
login node it returns nothing while `--node=d1028` lists my running job, so the check never finds the other jobs and
every process of the user on the node is killed. Using the node's own name (for example `--node=$(hostname -s)` or
`$SLURMD_NODENAME`) would keep the other jobs alive.

Could you have a look? Thank you,
Hana Feng (feng.yi3)
