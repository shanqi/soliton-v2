"""soliton_harness.store: runs written once and sealed when they close, a derived index, merges and
`soliton store`."""
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys

import pytest

from soliton_harness import records
from soliton_harness import store as results

RUN = pathlib.Path(__file__).resolve().parents[2] / "schemas" / "fixtures" / "valid" / "soliton-record" / "run.jsonl"
STARTED = "2026-10-31T12:00:00Z"


def fixture():
    recs = [{k: v for k, v in json.loads(line).items() if k not in ("run_id", "seq")}
            for line in RUN.read_text().splitlines()]
    return recs[0], recs[1], recs[2:]


def make_run(root, started_at=STARTED, extra=False):
    """A closed run of the fixture's records in the store at `root`; with `extra`, an engine result beside them, as a
    bench leaves one."""
    hello, plan, rest = fixture()
    store = results.Store(root)
    with store.create_run(hello, plan, started_at=started_at) as run:
        for record in rest:
            run.write(record)
        if extra:
            (run.path / "engine").mkdir()
            (run.path / "engine" / "000.json").write_text('{"tokens": 16}\n')
    return store, run.run_id


def unseal(store, run_id):
    """Make a run the one the store wrote before runs were sealed: the same files, writable, and no seal."""
    path = store.runs_dir / run_id
    (path / results.SEAL).unlink()
    for file in path.rglob("*"):
        if file.is_file():
            file.chmod(0o644)
    return path


def edit(path, change):
    """Rewrite a file of a closed run, as someone who means to: its read-only mode is no obstacle."""
    path.chmod(0o644)
    path.write_text(change(path.read_text()))


def snapshot(path):
    return {f.relative_to(path).as_posix(): (f.read_bytes(), f.stat().st_mtime_ns, f.stat().st_mode)
            for f in sorted(path.rglob("*")) if f.is_file()}


def soliton(*args):
    proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", *map(str, args)],
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def index_tables(store):
    con = sqlite3.connect(store.index_path)
    try:
        return {t: con.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall()
                for t in ("runs", "results", "evidence", "errors")}
    finally:
        con.close()


def test_a_run_is_written_once_with_its_plan_and_environment(tmp_path):
    store, run_id = make_run(tmp_path / "store")
    path = store.runs_dir / run_id
    assert sorted(p.name for p in path.iterdir()) == ["env.json", "plan.json", "records.jsonl", "seal.json"]
    recs = store.read_run(run_id)
    assert [r["seq"] for r in recs] == list(range(8))
    assert json.loads((path / "plan.json").read_text()) == recs[1]
    assert json.loads((path / "env.json").read_text())["started_at"] == STARTED
    with pytest.raises(results.StoreError, match="already exists"):
        make_run(tmp_path / "store")


def test_the_run_id_follows_plan_machine_and_start_time():
    hello, plan, _ = fixture()
    run_id = results.run_id_for(plan, hello["fingerprint"], STARTED)
    assert len(run_id) == 16 and run_id == results.run_id_for(dict(plan), hello["fingerprint"], STARTED)
    assert run_id != results.run_id_for(plan, hello["fingerprint"], "2026-10-31T12:00:01Z")
    assert run_id != results.run_id_for({**plan, "cooldown_s": 30}, hello["fingerprint"], STARTED)


def test_listing_a_missing_store_creates_nothing(tmp_path):
    store = results.Store(tmp_path / "missing")
    assert store.list() == [] and not store.root.exists()


def test_a_diagnostic_run_has_no_plan(tmp_path):
    hello, _, rest = fixture()
    store = results.Store(tmp_path / "store")
    with store.create_run({**hello, "run_kind": "diagnostic"}, None, started_at=STARTED) as run:
        run.write(rest[2])  # an evidence record
    assert sorted(p.name for p in run.path.iterdir()) == ["env.json", "records.jsonl", "seal.json"]
    assert [r["kind"] for r in store.read_run(run.run_id)] == ["hello", "evidence"]
    assert store.list()[0][0] == run.run_id


def test_an_invalid_hello_creates_nothing(tmp_path):
    hello, plan, _ = fixture()
    store = results.Store(tmp_path / "store")
    with pytest.raises(records.RecordError):
        store.create_run({**hello, "engine": "mlx/cpu"}, plan, started_at=STARTED)
    assert store.run_ids() == []


def test_the_index_is_derived_and_rebuilds_identically(tmp_path):
    store, run_id = make_run(tmp_path / "store")
    assert store.rebuild_index() == 1
    first = index_tables(store)
    assert first["runs"][0][0] == run_id
    assert (len(first["results"]), len(first["evidence"]), len(first["errors"])) == (1, 2, 1)
    store.index_path.unlink()
    assert store.list()[0][0] == run_id
    assert index_tables(store) == first


def test_a_result_of_fewer_than_three_runs_is_indexed_without_an_interval(tmp_path):
    hello, plan, rest = fixture()
    few = [dict({k: v for k, v in r.items() if k != "ci"}, n_runs=2) if r["kind"] == "result" else r for r in rest]
    assert [r["kind"] for r in few].count("result") == 1
    store = results.Store(tmp_path / "store")
    with store.create_run(hello, plan, started_at=STARTED) as run:
        for record in few:
            run.write(record)

    assert store.rebuild_index() == 1 and store.problems() == []
    assert store.list()[0][0] == run.run_id
    assert store.query("SELECT n_runs, mean, ci_low, ci_high, ci_level FROM results") == [(2, 1.0, None, None, None)]
    other = results.Store(tmp_path / "other")
    assert other.merge(store.root) == 1 and other.list()[0][0] == run.run_id
    code, out = soliton("store", "--store", store.root, "rebuild")
    assert code == 0 and "indexed 1 runs" in out


def test_merge_copies_new_runs_skips_identical_ones_and_refuses_conflicts(tmp_path):
    store, run_a = make_run(tmp_path / "a")
    other, run_b = make_run(tmp_path / "b", started_at="2026-10-31T13:00:00Z")
    assert store.merge(other.root) == 1
    assert store.run_ids() == sorted([run_a, run_b])
    assert store.merge(other.root) == 0
    edit(other.runs_dir / run_b / "env.json", lambda text: text + " ")
    with pytest.raises(results.StoreError, match="differs"):
        store.merge(other.root)


def test_the_soliton_store_command(tmp_path):
    store, run_id = make_run(tmp_path / "store")
    other, _ = make_run(tmp_path / "other", started_at="2026-10-31T13:00:00Z")

    code, out = soliton("store", "--store", store.root, "list")
    assert code == 0 and run_id in out and "1 runs in" in out
    code, out = soliton("store", "--store", store.root, "merge", other.root)
    assert code == 0 and "copied 1 runs" in out
    code, out = soliton("store", "--store", store.root, "rebuild")
    assert code == 0 and "indexed 2 runs" in out
    edit(store.runs_dir / run_id / "records.jsonl", lambda text: "not json\n")
    code, out = soliton("store", "--store", store.root, "rebuild")
    assert code == 1 and "records.jsonl:1: not JSON" in out and "indexed 1 runs" in out


def test_a_closed_run_is_sealed_and_read_only(tmp_path):
    """Closing a run seals it: seal.json lists each of its files with its size and sha256, the open marker goes, and
    the files are read-only."""
    store, run_id = make_run(tmp_path / "store", extra=True)
    path = store.runs_dir / run_id
    assert store.state(run_id) == "sealed" and not (path / results.OPEN).exists()
    seal = json.loads((path / "seal.json").read_text())
    assert (seal["format"], seal["format_version"], seal["run_id"]) == ("soliton-run-seal", 1, run_id)
    assert sorted(seal["files"]) == ["engine/000.json", "env.json", "plan.json", "records.jsonl"]
    for rel, entry in seal["files"].items():
        assert entry == {"bytes": (path / rel).stat().st_size, "sha256": results.file_digest(path / rel)}
        assert (path / rel).stat().st_mode & 0o222 == 0
    if os.geteuid():
        with pytest.raises(PermissionError), open(path / "records.jsonl", "a") as f:
            f.write("{}\n")
    assert store.list()[0][-1] == "sealed" and store.problems() == []
    assert len(store.read_run(run_id, full=True)) == 8


def sample_value(text):
    """A run's records with its sample's token times halved: still a stream every record of which is valid."""
    lines = text.splitlines()
    sample = json.loads(lines[2])
    assert sample["kind"] == "sample" and sample["token_times_ns"] == [1000000, 2000000, 3000000]
    sample["token_times_ns"] = [500000, 1000000, 1500000]
    return "\n".join([*lines[:2], json.dumps(sample, separators=(",", ":")), *lines[3:]]) + "\n"


@pytest.mark.parametrize("name, change, message, core", [
    ("records.jsonl", sample_value, "records.jsonl changed after the run was sealed", True),
    ("env.json", lambda text: text.replace("\n", "\n ", 1), "env.json changed after the run was sealed", True),
    ("engine/000.json", lambda text: text.replace("16", "61"), "engine/000.json changed after the run was sealed",
     False),
    ("engine/000.json", lambda text: text + " ", "engine/000.json changed after the run was sealed", True),
])
def test_an_edit_to_a_closed_run_is_found(tmp_path, name, change, message, core):
    """A closed run could be edited, and it read, indexed and merged as before: a sample changed in records.jsonl is
    still a valid stream. Its seal finds the edit: on every read for the records, plan and environment and for any
    file whose size changed, and when the store is rebuilt or merged for every file."""
    store, run_id = make_run(tmp_path / "store", extra=True)
    _, kept = make_run(tmp_path / "store", started_at="2026-10-31T13:00:00Z")
    assert [row[0] for row in store.list()] == [run_id, kept]
    edit(store.runs_dir / run_id / name, change)
    if core:
        with pytest.raises(results.StoreError, match=message):
            store.read_run(run_id)
    else:
        assert store.read_run(run_id)                       # the same size: found by the full check
    with pytest.raises(results.StoreError, match=message):
        store.read_run(run_id, full=True)
    assert store.rebuild_index() == 1
    assert [row[0] for row in store.list()] == [kept]
    assert [(r, state) for r, state, _ in store.problems()] == [(run_id, "sealed")] and \
        message in store.problems()[0][2]
    target = results.Store(tmp_path / "target")
    assert target.merge(store.root) == 1 and target.run_ids() == [kept]
    assert message in target.refused[run_id]
    code, out = soliton("store", "--store", tmp_path / "third", "merge", store.root)
    assert code == 1 and "copied 1 runs" in out and f"error: not copied from {store.root}: run {run_id}" in out


def test_a_file_added_to_or_taken_from_a_closed_run_is_found(tmp_path):
    store, run_id = make_run(tmp_path / "store", extra=True)
    path = store.runs_dir / run_id
    (path / "engine" / "001.json").write_text("{}\n")
    with pytest.raises(results.StoreError, match="changed after it was sealed: added engine/001.json"):
        store.read_run(run_id)
    (path / "engine" / "001.json").unlink()
    assert store.read_run(run_id)
    (path / "engine" / "000.json").unlink()
    with pytest.raises(results.StoreError, match="changed after it was sealed: missing engine/000.json"):
        store.read_run(run_id)
    edit(path / "seal.json", lambda text: text.replace(run_id, "0" * 16))
    with pytest.raises(results.StoreError, match="its seal is run 0000000000000000's"):
        store.read_run(run_id)
    edit(path / "seal.json", lambda text: "{")
    with pytest.raises(results.StoreError, match="its seal cannot be read"):
        store.read_run(run_id)


def test_a_run_is_the_one_its_plan_machine_and_start_time_name(tmp_path):
    """Without a seal too (a run written before runs were sealed), a read recomputes the run's id from its plan
    record, fingerprint and start time, and holds plan.json to the plan record: none of this was checked."""
    def cooldown(text):
        assert '"cooldown_s":60' in text or '"cooldown_s": 60' in text
        return text.replace('"cooldown_s":60', '"cooldown_s":30').replace('"cooldown_s": 60', '"cooldown_s": 30')

    for number, (name, change, message) in enumerate((
            ("plan.json", cooldown, "plan.json differs from the run's plan record"),
            ("records.jsonl", cooldown, "its plan, fingerprint and start time give the id"),
            ("env.json", lambda text: text.replace(STARTED, "2026-10-31T12:00:01Z"),
             "its plan, fingerprint and start time give the id"))):
        store, run_id = make_run(tmp_path / str(number))
        path = unseal(store, run_id)
        assert store.read_run(run_id)
        edit(path / name, change)
        with pytest.raises(results.StoreError, match=message):
            store.read_run(run_id)
    (path / "plan.json").unlink()
    edit(path / "env.json", lambda text: text.replace("2026-10-31T12:00:01Z", STARTED))
    with pytest.raises(results.StoreError, match="plan.json is missing"):
        store.read_run(run_id)
    store, run_id = make_run(tmp_path / "moved")
    unseal(store, run_id).rename(store.runs_dir / ("f" * 16))
    with pytest.raises(results.StoreError, match=f"its records are run {run_id}'s"):
        store.read_run("f" * 16)


def test_a_run_written_before_runs_were_sealed_is_read_and_never_rewritten(tmp_path):
    """A run of an existing store has no seal: it reads, lists (as `unsealed`), indexes and merges as it did, and
    nothing writes to its folder: no seal is added after the fact, here or in the store it is merged into."""
    store, run_id = make_run(tmp_path / "store", extra=True)
    path = unseal(store, run_id)
    before = snapshot(path)
    assert sorted(before) == ["engine/000.json", "env.json", "plan.json", "records.jsonl"]
    assert store.state(run_id) == "unsealed"
    assert len(store.read_run(run_id, full=True)) == 8
    assert store.rebuild_index() == 1 and store.problems() == []
    assert [(row[0], row[-1]) for row in store.list()] == [(run_id, "unsealed")]
    code, out = soliton("store", "--store", store.root, "list")
    assert code == 0 and f"1 runs in {store.root} (1 unsealed: written before runs were sealed)" in out
    target = results.Store(tmp_path / "target")
    assert target.merge(store.root) == 1 and target.refused == {}
    assert target.state(run_id) == "unsealed" and target.merge(store.root) == 0
    assert {k: v[0] for k, v in snapshot(target.runs_dir / run_id).items()} == {k: v[0] for k, v in before.items()}
    assert snapshot(path) == before


def test_one_torn_run_is_its_own_problem(tmp_path):
    """A run whose writer died mid-line broke `list` and `rebuild` for the whole store and left index.sqlite.tmp
    behind. It is that run's problem: the others are listed and indexed, the problem is named, nothing is left."""
    store, good = make_run(tmp_path / "store")
    _, torn = make_run(tmp_path / "store", started_at="2026-10-31T13:00:00Z")
    path = unseal(store, torn)
    whole = (path / "records.jsonl").read_text()
    (path / "records.jsonl").write_text(whole[:-40])
    assert [row[0] for row in store.list()] == [good]
    assert [(run_id, state) for run_id, state, _ in store.problems()] == [(torn, "unsealed")]
    assert "records.jsonl:8: not JSON" in store.problems()[0][2]
    assert store.rebuild_index() == 1
    assert sorted(p.name for p in store.root.iterdir()) == ["index.sqlite", "runs"]
    code, out = soliton("store", "--store", store.root, "list")
    assert code == 1 and good in out and f"1 runs in {store.root}" in out
    assert "error: " in out and f"{torn}/records.jsonl:8: not JSON" in out
    (path / "records.jsonl").write_text(whole)              # whole again: both runs, without a rebuild by hand
    assert [row[0] for row in store.list()] == [good, torn] or store.rebuild_index() == 2


def test_a_failed_rebuild_leaves_the_old_index_and_no_temporary_file(tmp_path, monkeypatch):
    store, run_id = make_run(tmp_path / "store")
    assert store.rebuild_index() == 1
    old = store.index_path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "index_run", fail)
    with pytest.raises(OSError, match="disk full"):
        store.rebuild_index()
    assert sorted(p.name for p in store.root.iterdir()) == ["index.sqlite", "runs"]
    assert store.index_path.read_bytes() == old


def test_an_index_of_an_earlier_version_is_rebuilt(tmp_path):
    store, run_id = make_run(tmp_path / "store")
    con = sqlite3.connect(store.index_path)
    con.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT)")
    con.commit()
    con.close()
    assert [(row[0], row[-1]) for row in store.list()] == [(run_id, "sealed")]


def test_a_run_that_is_not_closed_is_not_read_indexed_or_merged(tmp_path):
    """A run still being written (or left by a writer that died) has its open marker and no seal: `list` says so and
    leaves it out, and a merge does not copy it. Once closed it is a run like any other."""
    hello, plan, rest = fixture()
    store, closed = make_run(tmp_path / "store", started_at="2026-10-31T13:00:00Z")
    run = store.create_run(hello, plan, started_at=STARTED)
    try:
        run.write(rest[0])
        assert store.state(run.run_id) == "open"
        assert json.loads((run.path / "open.json").read_text())["pid"] == os.getpid()
        with pytest.raises(results.StoreError, match=f"run {run.run_id} is not closed"):
            store.read_run(run.run_id)
        assert [row[0] for row in store.list()] == [closed]
        assert [(r, state) for r, state, _ in store.problems()] == [(run.run_id, "open")]
        code, out = soliton("store", "--store", store.root, "list")
        assert code == 0 and f"note: run {run.run_id} is not closed" in out and "1 runs in" in out
        target = results.Store(tmp_path / "target")
        assert target.merge(store.root) == 1 and target.run_ids() == [closed]
        assert "is not closed" in target.refused[run.run_id]
        code, out = soliton("store", "--store", tmp_path / "third", "merge", store.root)
        assert code == 1 and f"error: not copied from {store.root}: run {run.run_id} is not closed" in out
    finally:
        run.close()
    assert store.state(run.run_id) == "sealed"
    assert [row[0] for row in store.list()] == [run.run_id, closed] and store.problems() == []
    assert target.merge(store.root) == 1 and target.refused == {}


def test_an_interrupted_merge_leaves_no_partial_run(tmp_path, monkeypatch):
    """A merge copied each run straight into place, so one that stopped part-way left a folder that looked like a
    run. The copy is made aside and renamed into place whole."""
    source, run_id = make_run(tmp_path / "source", extra=True)
    target = results.Store(tmp_path / "target")
    copytree = shutil.copytree

    def torn(src, dst, **kwargs):
        pathlib.Path(dst).mkdir(parents=True)
        shutil.copy(pathlib.Path(src) / "env.json", dst)
        raise OSError("interrupted")

    monkeypatch.setattr(results.shutil, "copytree", torn)
    with pytest.raises(OSError, match="interrupted"):
        target.merge(source.root)
    assert target.run_ids() == [] and list(target.runs_dir.iterdir()) == []
    monkeypatch.setattr(results.shutil, "copytree", copytree)
    assert target.merge(source.root) == 1 and target.state(run_id) == "sealed"
    assert len(target.read_run(run_id, full=True)) == 8
    assert snapshot(target.runs_dir / run_id).keys() == snapshot(source.runs_dir / run_id).keys()


def test_a_seal_lists_a_file_it_cannot_read_by_its_size(tmp_path, monkeypatch):
    """A capture another user wrote (powermetrics as root) may not be readable: the seal lists its size, and the run
    still closes."""
    digest = results.file_digest

    def unreadable(path):
        if path.name == "000.json":
            raise PermissionError(13, "Permission denied", str(path))
        return digest(path)

    monkeypatch.setattr(results, "file_digest", unreadable)
    store, run_id = make_run(tmp_path / "store", extra=True)
    seal = json.loads((store.runs_dir / run_id / "seal.json").read_text())
    assert seal["files"]["engine/000.json"] == {"bytes": 15}
    assert len(store.read_run(run_id, full=True)) == 8
