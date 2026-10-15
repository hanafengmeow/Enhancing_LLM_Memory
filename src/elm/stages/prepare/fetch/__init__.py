"""The prepare stage's fetchers of outside data (structure.md: a service a stage uses lives in that stage's fetch/):
Semantic Scholar co-authors without a key (coauthors_s2.py, scripts/prepare/fetch_coauthors.py) and with a key
through the old team's code (collaborators_s2.py, scripts/prepare/fetch_collaborators.py). Network calls with
resumable caches under data/prepared/; their raw fetches are the only copy and are never deleted (data.md)."""
