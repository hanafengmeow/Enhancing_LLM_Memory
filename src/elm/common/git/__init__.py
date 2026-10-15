"""The git side of the runs: the git command line (git_cli.py: the lock, commits of given paths, the fast-forward and
unfinished-operation checks) and the way finished runs reach GitHub and come back (publish.py: a job commits and pushes
its complete runs; push_results.py --sync on the laptop or in a CPU job merges both sides, submit.sh uses plain git). Knows nothing about models
or the task, like the rest of common/."""
