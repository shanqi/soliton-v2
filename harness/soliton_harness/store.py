"""The results store: one directory per run, written once, plus an index derived from the runs.

    <store>/runs/<run-id>/plan.json       the run plan, written before measuring
    <store>/runs/<run-id>/env.json        machine fingerprint, start time, harness and toolchain versions
    <store>/runs/<run-id>/records.jsonl   every record of the run, in order
    <store>/index.sqlite                  derived from runs/; `soliton store rebuild` regenerates it

Nothing here modifies or deletes a run. The run id is derived from the plan, the machine fingerprint and
the start time.
"""
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3

from . import records

INDEX_TABLES = """
CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT, engine TEXT, run_kind TEXT, bundle_hash TEXT,
                   chip TEXT, os_build TEXT, harness TEXT, records INTEGER, samples INTEGER, errors INTEGER);
CREATE TABLE results (run_id TEXT, engine TEXT, workload TEXT, prompt_tokens INTEGER, generate_tokens INTEGER,
                      metric TEXT, unit TEXT, n_runs INTEGER, mean REAL, p50 REAL, p90 REAL, p99 REAL,
                      ci_low REAL, ci_high REAL, ci_level REAL, baseline TEXT, ratio REAL, verdict TEXT, arm TEXT,
                      baseline_arm TEXT, prompt_set TEXT, content_type TEXT);
CREATE TABLE evidence (run_id TEXT, level TEXT, source TEXT, engine TEXT, function TEXT, control TEXT,
                       ne_share REAL, gpu_share REAL, cpu_share REAL);
CREATE TABLE errors (run_id TEXT, error TEXT, message TEXT);
"""


class StoreError(Exception):
    """A store operation that would overwrite, lose or mix up runs."""


def utc_now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_for(plan, fingerprint, started_at):
    canonical = json.dumps({"plan": plan, "fingerprint": fingerprint, "started_at": started_at},
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def write_json(path, value):
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def same_tree(a, b):
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    return files_a == files_b and all((a / f).read_bytes() == (b / f).read_bytes() for f in files_a)


class Run:
    """An open run: append records with write(), then close()."""

    def __init__(self, path, writer):
        self.path, self.writer = path, writer
        self.run_id = writer.run_id

    def write(self, record):
        return self.writer.write(record)

    def close(self):
        self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Store:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.runs_dir = self.root / "runs"
        self.index_path = self.root / "index.sqlite"

    def create_run(self, hello, plan, started_at=None):
        """Start a run from its hello and plan records (without run_id and seq) and return it open.

        A diagnostic run, such as a placement run, has no benchmark plan: pass plan=None.
        """
        started_at = started_at or utc_now()
        body = {k: v for k, v in plan.items() if k not in ("run_id", "seq")} if plan is not None else None
        identity = body if body is not None else {k: hello.get(k) for k in ("engine", "bundle_hash", "run_kind")}
        run_id = run_id_for(identity, hello.get("fingerprint"), started_at)
        records.validate({**hello, "run_id": run_id, "seq": 0})
        if body is not None:
            records.validate({**body, "run_id": run_id, "seq": 1})
        path = self.runs_dir / run_id
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            raise StoreError(f"run {run_id} already exists in {self.root}") from None
        writer = records.RecordWriter(path / "records.jsonl", run_id)
        writer.write(hello)
        if body is not None:
            write_json(path / "plan.json", writer.write(body))
        write_json(path / "env.json", {"started_at": started_at, "fingerprint": hello["fingerprint"],
                                       "harness": hello["harness"], "toolchain": hello["toolchain"]})
        return Run(path, writer)

    def run_ids(self):
        return sorted(p.name for p in self.runs_dir.iterdir() if p.is_dir()) if self.runs_dir.is_dir() else []

    def read_run(self, run_id):
        return records.read(self.runs_dir / run_id / "records.jsonl")

    def rebuild_index(self):
        """Regenerate index.sqlite from runs/ and return the number of runs indexed."""
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_name("index.sqlite.tmp")
        tmp.unlink(missing_ok=True)
        con = sqlite3.connect(tmp)
        try:
            con.executescript(INDEX_TABLES)
            for run_id in self.run_ids():
                self.index_run(con, run_id)
            con.commit()
        finally:
            con.close()
        os.replace(tmp, self.index_path)
        return len(self.run_ids())

    def index_run(self, con, run_id):
        recs = self.read_run(run_id)
        env = json.loads((self.runs_dir / run_id / "env.json").read_text(encoding="utf-8"))
        hello = recs[0]
        kinds = [r["kind"] for r in recs]
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, env["started_at"], hello["engine"], hello["run_kind"], hello["bundle_hash"],
                     hello["fingerprint"]["chip"], hello["fingerprint"]["os_build"], hello["harness"], len(recs),
                     kinds.count("sample"), kinds.count("error")))
        for r in recs:
            if r["kind"] == "result":
                cmp, op = r.get("comparison", {}), r["operating_point"]   # a content point has no prompt_tokens
                con.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (run_id, r["engine"], r["workload"], op.get("prompt_tokens"), op["generate_tokens"],
                             r["metric"], r["unit"], r["n_runs"], r["mean"], r["p50"], r["p90"], r["p99"],
                             r["ci"]["low"], r["ci"]["high"], r["ci"]["level"], cmp.get("baseline"), cmp.get("ratio"),
                             cmp.get("verdict"), r.get("arm"), cmp.get("baseline_arm"), op.get("prompt_set"),
                             op.get("content_type")))
            elif r["kind"] == "evidence":
                shares = r.get("shares", {})
                con.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?)",
                            (run_id, r["level"], r["source"], r["engine"], r["function"], r.get("control"),
                             shares.get("neural_engine"), shares.get("gpu"), shares.get("cpu")))
            elif r["kind"] == "error":
                con.execute("INSERT INTO errors VALUES (?,?,?)", (run_id, r["error"], r["message"]))

    def list(self):
        """One row per run: id, start time, engine, run kind, chip, OS build, record, sample and error counts."""
        if not self.run_ids():
            return []
        if not self.index_path.exists():
            self.rebuild_index()
        con = sqlite3.connect(self.index_path)
        try:
            return con.execute("SELECT run_id, started_at, engine, run_kind, chip, os_build, records, samples, "
                               "errors FROM runs ORDER BY started_at, run_id").fetchall()
        finally:
            con.close()

    def merge(self, source):
        """Copy the runs of another store that this one lacks; identical runs are skipped, differing ones refused."""
        other = Store(source)
        copied = 0
        for run_id in other.run_ids():
            src, dst = other.runs_dir / run_id, self.runs_dir / run_id
            if dst.exists():
                if not same_tree(src, dst):
                    raise StoreError(f"run {run_id} differs between {other.root} and {self.root}")
                continue
            other.read_run(run_id)  # a run is copied only if it reads back cleanly
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
            copied += 1
        self.rebuild_index()
        return copied


def add_command(subparsers):
    """Register `soliton store list | rebuild | merge <dir>`."""
    parser = subparsers.add_parser("store", help="list, rebuild or merge a results store")
    parser.add_argument("--store", type=pathlib.Path, default=pathlib.Path("harness/results"),
                        help="root of the results store (default: harness/results)")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="list the runs in the store")
    actions.add_parser("rebuild", help="regenerate index.sqlite from runs/")
    actions.add_parser("merge", help="copy the runs of another store into this one").add_argument(
        "source", type=pathlib.Path)
    parser.set_defaults(handler=run_command)


def run_command(args):
    store = Store(args.store)
    try:
        if args.action == "list":
            rows = store.list()
            for row in rows:
                print("  ".join(str(v) for v in row))
            print(f"{len(rows)} runs in {store.root}")
        elif args.action == "rebuild":
            print(f"indexed {store.rebuild_index()} runs in {store.index_path}")
        else:
            print(f"copied {store.merge(args.source)} runs from {args.source} into {store.root}")
    except (StoreError, records.RecordError) as exc:
        print(f"error: {exc}")
        return 1
    return 0
