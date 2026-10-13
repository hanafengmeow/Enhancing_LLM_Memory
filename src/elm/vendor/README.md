# vendor/ -- copied code, not ours

These files are copied **unchanged** (except one import line) from the old
team's repository "Dreaming Up Authors" (Zhong et al.), so that our scores
are computed with exactly the same name-matching rules as their paper.

Old repo: `/Users/hanafeng/Desktop/NEU/Capstone/dataset/dreaming-up-authors-code-v0`

| File here            | Copied from (old repo path)        | What it does                                        |
|----------------------|------------------------------------|-----------------------------------------------------|
| `splitter.py`        | `src/dua/evaluate/splitter.py`     | Splits a raw author string into single names.        |
| `matcher.py`         | `src/dua/evaluate/matcher.py`      | Matches model names to true names (levels L1..L5).   |
| `metrics.py`         | `src/dua/evaluate/metrics.py`      | HR1..HR5 and perfect recall from (M, H, U).           |
| `LICENSE.dreaming-up-authors` | `LICENSE`                 | MIT license of the old repo.                          |

## The one change

In `matcher.py` the import line

```python
from dua.evaluate.splitter import NameSplitter
```

was changed to

```python
from .splitter import NameSplitter
```

so the file works inside our package without the old repo on `sys.path`.
Nothing else was edited.

## License

MIT (see `LICENSE.dreaming-up-authors`). Keep the license file next to the
copied code.

## Do not edit

Do not change these files. If we ever need different matching rules, write a
new module in `src/elm/` and keep this folder as the reference copy.
