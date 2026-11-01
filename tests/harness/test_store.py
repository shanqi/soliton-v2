"""soliton_harness.store: runs written once, a derived index, merges and `soliton store`."""
import json
import pathlib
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


def make_run(root, started_at=STARTED):
    hello, plan, rest = fixture()
    store = results.Store(root)
    with store.create_run(hello, plan, started_at=started_at) as run:
        for record in rest:
            run.write(record)
    return store, run.run_id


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
    assert sorted(p.name for p in path.iterdir()) == ["env.json", "plan.json", "records.jsonl"]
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
    assert sorted(p.name for p in run.path.iterdir()) == ["env.json", "records.jsonl"]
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


def test_merge_copies_new_runs_skips_identical_ones_and_refuses_conflicts(tmp_path):
    store, run_a = make_run(tmp_path / "a")
    other, run_b = make_run(tmp_path / "b", started_at="2026-10-31T13:00:00Z")
    assert store.merge(other.root) == 1
    assert store.run_ids() == sorted([run_a, run_b])
    assert store.merge(other.root) == 0
    with open(other.runs_dir / run_b / "env.json", "a") as f:
        f.write(" ")
    with pytest.raises(results.StoreError, match="differs"):
        store.merge(other.root)


def test_the_soliton_store_command(tmp_path):
    store, run_id = make_run(tmp_path / "store")
    other, _ = make_run(tmp_path / "other", started_at="2026-10-31T13:00:00Z")

    def soliton(*args):
        proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", *map(str, args)],
                              capture_output=True, text=True)
        return proc.returncode, proc.stdout + proc.stderr

    code, out = soliton("store", "--store", store.root, "list")
    assert code == 0 and run_id in out and "1 runs in" in out
    code, out = soliton("store", "--store", store.root, "merge", other.root)
    assert code == 0 and "copied 1 runs" in out
    code, out = soliton("store", "--store", store.root, "rebuild")
    assert code == 0 and "indexed 2 runs" in out
    (store.runs_dir / run_id / "records.jsonl").write_text("not json\n")
    code, out = soliton("store", "--store", store.root, "rebuild")
    assert code == 1 and "records.jsonl:1: not JSON" in out
