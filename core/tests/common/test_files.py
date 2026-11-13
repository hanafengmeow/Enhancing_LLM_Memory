"""Small file helpers (shared_core.common.files)."""

import json
import math
import tarfile

import pytest

from shared_core.common import files  # noqa: E402


def test_sha256_file(tmp_dir):
    f = tmp_dir / "x.txt"
    f.write_bytes(b"abc")
    assert files.sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_spaced_indexes():
    assert files.spaced_indexes(9108, None) == list(range(9108))      # no limit: everything
    assert files.spaced_indexes(10, 50) == list(range(10))            # limit larger than the list
    assert files.spaced_indexes(9108, 1) == [4554]                    # one paper: the middle one
    five = files.spaced_indexes(9108, 5)
    assert five == [0, 2277, 4554, 6830, 9107]                        # first, last, and evenly between
    assert five == files.spaced_indexes(9108, 5)                      # no randomness
    twenty = files.spaced_indexes(9108, 20)
    assert len(twenty) == 20 and twenty == sorted(set(twenty))
    assert twenty[0] == 0 and twenty[-1] == 9107


def test_jsonl_round_trip_keeps_unicode_and_skips_blank_lines(tmp_dir):
    p = files.write_jsonl(tmp_dir / "a.jsonl", [{"name": "Jürgen"}, {"name": "Zoë"}])
    assert "Jürgen" in p.read_text(encoding="utf-8")                   # not escaped
    p.write_text(p.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert files.read_jsonl(p) == [{"name": "Jürgen"}, {"name": "Zoë"}]
    assert files.read_jsonl(tmp_dir / "missing.jsonl") == []


def test_read_jsonl_resume_drops_a_torn_last_line(tmp_dir, capsys):
    p = tmp_dir / "rows.jsonl"
    assert files.read_jsonl_resume(p) == []                            # no file yet
    files.write_jsonl(p, [{"i": 0}, {"i": 1}, {"i": 2}])
    clean = p.read_bytes()
    p.write_bytes(clean + b'\n{"i": 3, "x": "cut he')                 # a blank line, then a write that was killed
    assert files.read_jsonl_resume(p) == [{"i": 0}, {"i": 1}, {"i": 2}]
    assert "torn last line" in capsys.readouterr().out
    assert p.read_bytes() == clean + b"\n"                             # cut back to the last complete line
    assert files.read_jsonl_resume(p) == [{"i": 0}, {"i": 1}, {"i": 2}] and p.read_bytes() == clean + b"\n"
    assert files.read_jsonl(p) == [{"i": 0}, {"i": 1}, {"i": 2}]        # the plain reader agrees
    p.write_bytes(b'{"i": 0}\nnot json\n{"i": 2}\n')                   # corruption in the middle is not silently dropped
    with pytest.raises(ValueError, match="line 2"):
        files.read_jsonl_resume(p)


def test_nan_to_none_and_atomic_write(tmp_dir):
    assert files.nan_to_none({"a": math.nan, "b": 1.0, "c": None}) == {"a": None, "b": 1.0, "c": None}
    target = tmp_dir / "x.json"
    files.write_json_atomic(target, {"k": "v"})
    assert target.read_text(encoding="utf-8") == '{"k": "v"}' and not (tmp_dir / "x.tmp").exists()


def test_pack_raw_writes_a_checked_archive(tmp_dir):
    cache = tmp_dir / "cache"
    cache.mkdir()
    raw = []
    for i in range(3):
        f = cache / f"k{i}.json"
        f.write_text(json.dumps({"i": i}), encoding="utf-8")
        raw.append(f)
    info = files.pack_raw(tmp_dir, raw)
    assert info["n_files"] == 3 and info["verified"] and info["sha256"] == files.sha256_file(tmp_dir / "raw.tar.gz")
    with tarfile.open(tmp_dir / "raw.tar.gz") as tar:
        assert sorted(m.name for m in tar) == ["raw/k0.json", "raw/k1.json", "raw/k2.json"]
    assert all(f.exists() for f in raw)                      # the cache is not touched


def test_a_killed_atomic_write_leaves_a_hidden_file_of_its_host_and_pid_that_git_ignores(tmp_dir, monkeypatch):
    import os
    import socket
    import subprocess
    from pathlib import Path
    host, pid = socket.gethostname().split(".")[0], os.getpid()
    assert files.temp_file_for(tmp_dir / "run.json") == tmp_dir / f".run.json.{host}.{pid}.tmp"   # two nodes, one pid: apart

    def killed(src, dst):
        raise OSError("killed before the rename")
    monkeypatch.setattr(files.os, "replace", killed)
    with pytest.raises(OSError, match="killed"):
        files.write_text_atomic(tmp_dir / "INDEX.md", "x")
    with pytest.raises(OSError, match="killed"):
        files.write_json_atomic(tmp_dir / "run.json", {"a": 1})
    left = sorted(p.name for p in tmp_dir.iterdir())
    assert left == [f".INDEX.md.{host}.{pid}.tmp", f".run.json.{host}.{pid}.tmp"]     # no half-written target
    repo = Path(__file__).resolve().parents[3]
    ignored = subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", "--no-index", f"data/runs/filter/x/{left[1]}"])
    assert ignored.returncode == 0                       # the data/**/.*.tmp rule keeps the leftover out of every commit
    for folder in ("core_test_experiment", "core"):      # ... and */data/**/.*.tmp under an experiment's and core's data/
        ignored = subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", "--no-index",
                                  f"{folder}/data/runs/select/x/{left[1]}"])
        assert ignored.returncode == 0, folder


def test_write_text_atomic_replaces_the_file_through_a_temporary_one(tmp_dir):
    from shared_core.common.files import write_text_atomic
    f = tmp_dir / "INDEX.md"
    f.write_text("old\n", encoding="utf-8")
    write_text_atomic(f, "new\n")
    assert f.read_text(encoding="utf-8") == "new\n" and [p.name for p in tmp_dir.iterdir()] == ["INDEX.md"]


def test_iter_jsonl_resume_streams_and_repairs_only_when_asked(tmp_dir, capsys):
    """The streaming reader of an appended file (the steer shards, every resume): a torn tail is left out; only
    ``repair`` cuts it off the file. ``jsonl_line`` writes NaN as null and ends the row with its newline."""
    import math

    p = tmp_dir / "rows.jsonl"
    p.write_text(files.jsonl_line({"i": 0, "x": math.nan}) + files.jsonl_line({"i": 1, "name": "Zoë"}) + '{"i": 2', encoding="utf-8")
    torn = p.read_bytes()
    assert list(files.iter_jsonl_resume(p)) == [{"i": 0, "x": None}, {"i": 1, "name": "Zoë"}] and p.read_bytes() == torn
    assert "left out" in capsys.readouterr().out
    assert list(files.iter_jsonl_resume(p, repair=True)) == [{"i": 0, "x": None}, {"i": 1, "name": "Zoë"}]
    assert p.read_bytes().endswith(b"\n") and b'"i": 2' not in p.read_bytes()
    assert list(files.iter_jsonl_resume(tmp_dir / "missing.jsonl")) == []


def test_a_complete_jsonl_file_is_compressed_and_read_back_the_same(tmp_dir):
    """compress_jsonl (a finished run's rows, 12 times smaller on the steering pilot): the plain file is replaced by
    <name>.gz, every reader of this module finds it, the rows come back unchanged; a torn file is refused."""
    from shared_core.common.files import compress_jsonl, compressed_path, iter_jsonl_resume, iter_lines, stored_path
    f = tmp_dir / "answers.jsonl"
    rows = [{"paper_id": f"p{i}", "text": "A. B; C. D"} for i in range(50)]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    plain = f.read_bytes()
    gz = compress_jsonl(f)
    assert gz == compressed_path(f) and gz.exists() and not f.exists() and stored_path(f) == gz
    assert list(iter_jsonl_resume(f)) == rows and b"".join(iter_lines(f)) == plain
    assert compress_jsonl(f) == gz                                         # compressed before: nothing to do
    torn = tmp_dir / "torn.jsonl"
    torn.write_text('{"a": 1}\n{"a": ', encoding="utf-8")
    with pytest.raises(ValueError, match="torn line"):
        compress_jsonl(torn)
    assert list(iter_lines(tmp_dir / "none.jsonl")) == [] and list(iter_jsonl_resume(tmp_dir / "none.jsonl")) == []


SURNAMES = ("Wu", "Park", "Zhang", "Lee", "Kim", "Smith", "Garcia", "Ma", "Chi", "Oliveira")


def test_the_same_rows_compress_to_the_same_bytes_at_any_time_in_any_process(tmp_dir, monkeypatch):
    """The gzip header holds no time and no file name (user, 2026-11-13; gen-select's step-2 check found two
    compressions of the same rows differing in the header only): two compressions more than a second apart, the second
    as another process (another pid, so another temporary file), give identical bytes; the rows read back unchanged;
    a stored .gz (no plain file left) is never rewritten."""
    import time
    from shared_core.common import files
    rows = "".join(json.dumps({"paper_id": f"p{i}", "sample_index": i % 3}) + "\n" for i in range(40))
    (tmp_dir / "one").mkdir()
    (tmp_dir / "two").mkdir()
    (tmp_dir / "one" / "samples.jsonl").write_text(rows, encoding="utf-8")
    (tmp_dir / "two" / "samples.jsonl").write_text(rows, encoding="utf-8")
    first = files.compress_jsonl(tmp_dir / "one" / "samples.jsonl")
    time.sleep(1.1)
    monkeypatch.setattr(files.os, "getpid", lambda: 4242)
    second = files.compress_jsonl(tmp_dir / "two" / "samples.jsonl")
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes()[4:8] == b"\0\0\0\0" and not first.read_bytes()[3] & 8   # mtime 0, no file name
    assert b"".join(files.iter_lines(tmp_dir / "two" / "samples.jsonl")).decode("utf-8") == rows
    import random
    import zlib
    rng = random.Random(7)                              # rows whose deflate stream differs at levels 1, 5, 6, 7 and 9
    def names():
        return "; ".join(f"{rng.choice('ABCDEFGH')}. {rng.choice(SURNAMES)}" for _ in range(rng.randint(1, 8)))
    varied = "".join(json.dumps({"paper_id": f"p{i}", "text": names()}) + "\n" for i in range(3000)).encode("utf-8")
    (tmp_dir / "varied.jsonl").write_bytes(varied)
    body = files.compress_jsonl(tmp_dir / "varied.jsonl").read_bytes()[10:-8]   # between the header and the trailer

    def deflate(level):
        c = zlib.compressobj(level, zlib.DEFLATED, -15)
        return c.compress(varied) + c.flush()
    assert body == deflate(6) and all(body != deflate(level) for level in (1, 5, 7, 9))   # level 6, pinned
    stored, stamp = second.read_bytes(), second.stat().st_mtime_ns
    assert files.compress_jsonl(tmp_dir / "two" / "samples.jsonl") == second
    assert second.read_bytes() == stored and second.stat().st_mtime_ns == stamp


def test_float_or_nan_reads_a_stored_value():
    """One reader of a stored number (the steer summaries' metrics, the proxy check's kept settings): None, missing
    and text -> NaN; a yes/no metric (bool) counts as 1 / 0, or is NaN where only a number is valid."""
    assert files.float_or_nan(2) == 2.0 and files.float_or_nan("0.5") == 0.5 and files.float_or_nan(True) == 1.0
    assert files.float_or_nan(False) == 0.0 and math.isnan(files.float_or_nan(True, bool_counts=False))
    assert files.float_or_nan(1.5, bool_counts=False) == 1.5
    assert all(math.isnan(files.float_or_nan(v)) for v in (None, "n/a", [1], float("nan")))


def test_save_tensor_atomic_writes_through_a_temporary_file_and_leaves_none_on_failure(tmp_dir, monkeypatch):
    torch = pytest.importorskip("torch", reason="optional: pip install torch")
    f = files.save_tensor_atomic(tmp_dir / "t.pt", {"x": torch.arange(3)})
    assert f == tmp_dir / "t.pt" and torch.load(f)["x"].tolist() == [0, 1, 2] and [p.name for p in tmp_dir.iterdir()] == ["t.pt"]

    def boom(data, path):
        open(path, "wb").write(b"half")                                     # half a file, then the disk is full
        raise OSError("disk full")
    with monkeypatch.context() as m:                                    # only torch.save, not the conftest's CORE_*
        m.setattr(torch, "save", boom)
        with pytest.raises(OSError, match="disk full"):
            files.save_tensor_atomic(tmp_dir / "t.pt", {"x": torch.arange(4)})
    assert [p.name for p in tmp_dir.iterdir()] == ["t.pt"]                  # the old file kept, no temporary file left
    assert torch.load(tmp_dir / "t.pt")["x"].tolist() == [0, 1, 2]
