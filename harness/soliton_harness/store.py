"""The results store: one directory per run, written once, plus an index derived from the runs.

    <store>/runs/<run-id>/plan.json       the run plan, written before measuring
    <store>/runs/<run-id>/env.json        machine fingerprint, start time, harness and toolchain versions
    <store>/runs/<run-id>/records.jsonl   every record of the run, in order
    <store>/runs/<run-id>/open.json       while the run is being written: who writes it; removed when it closes
    <store>/runs/<run-id>/seal.json       written when the run closes: the size and sha256 of each of its files
    <store>/index.sqlite                  derived from runs/; `soliton store rebuild` regenerates it

Nothing here modifies or deletes a run. The run id is derived from the plan, the machine fingerprint and
the start time.

A run is sealed when it closes: seal.json lists every file of the run folder, and the files are made
read-only. Reading a run checks it: its records, that its id is the one its plan, fingerprint and start
time give, that plan.json is its plan record, and its seal (the records, plan and environment files
against their digests, every other file's presence and size; `rebuild` and `merge` re-hash every file).
So an edit to a closed run is found, unless whoever made it also rewrote the seal: the seal is a
digest, not a signature. A run written before runs were sealed has neither seal.json nor open.json: it
is read and checked the same way, reported as `unsealed`, and never rewritten. A run with open.json and
no seal is not closed (still being written, or its writer was interrupted): it is listed as such, and
neither indexed nor merged. One run that fails its checks is that run's problem: the others are listed,
indexed and merged as before.
"""
import contextlib
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3
import tempfile

from . import records

SEAL, OPEN = "seal.json", "open.json"
SEAL_FORMAT = "soliton-run-seal"
CORE = ("records.jsonl", "plan.json", "env.json")      # the files every read of a sealed run re-hashes
UNSEALED = frozenset({SEAL, OPEN, ".DS_Store"})        # a run folder's files that its seal does not list
INDEX_VERSION = 2
CHUNK = 1 << 24
INDEX_TABLES = """
CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT, engine TEXT, run_kind TEXT, bundle_hash TEXT,
                   chip TEXT, os_build TEXT, harness TEXT, records INTEGER, samples INTEGER, errors INTEGER,
                   state TEXT);
CREATE TABLE problems (run_id TEXT PRIMARY KEY, state TEXT, problem TEXT);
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


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def run_files(path):
    """The files a run's seal lists, as {relative path: path}: every file under the run folder but the seal, the
    open marker and Finder's `.DS_Store`. A symbolic link is listed as itself, never followed."""
    found = {}
    for directory, names, files in os.walk(path):
        here = pathlib.Path(directory)
        for name in [*files, *(n for n in names if (here / n).is_symlink())]:
            rel = (here / name).relative_to(path).as_posix()
            if rel not in UNSEALED and name != ".DS_Store":
                found[rel] = here / name
    return dict(sorted(found.items()))


def describe_file(path, digest=True):
    """A file as a seal lists it: its size and sha256, or a symbolic link's target. A file this user cannot read (a
    capture another user wrote) is listed by its size alone."""
    if path.is_symlink():
        return {"link": os.readlink(path)}
    entry = {"bytes": path.stat().st_size}
    if digest:
        with contextlib.suppress(PermissionError):
            entry["sha256"] = file_digest(path)
    return entry


def state_of(path):
    """`sealed` (seal.json), `open` (open.json and no seal: not closed) or `unsealed` (neither: written before runs
    were sealed)."""
    return "sealed" if (path / SEAL).is_file() else "open" if (path / OPEN).is_file() else "unsealed"


def seal(path, run_id):
    """Seal the closed run at `path`: seal.json, written whole or not at all, lists every file's size and sha256; the
    files become read-only and the open marker goes. A run that has a seal keeps it."""
    if (path / SEAL).exists():
        return
    files = run_files(path)
    document = {"format": SEAL_FORMAT, "format_version": 1, "run_id": run_id, "sealed_at": utc_now(),
                "files": {rel: describe_file(file) for rel, file in files.items()}}
    tmp = path / (SEAL + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(document, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o444)
    os.rename(tmp, path / SEAL)
    for file in files.values():
        if not file.is_symlink():
            with contextlib.suppress(OSError):      # a file this user does not own keeps its mode
                os.chmod(file, 0o444)
    (path / OPEN).unlink(missing_ok=True)


def check_seal(path, run_id, full):
    """StoreError unless the sealed run at `path` is as its seal lists it: the same files, each of its size, the
    records, plan and environment files of their digests, and with `full` every file of its digest."""
    try:
        document = json.loads((path / SEAL).read_text(encoding="utf-8"))
        listed = document["files"]
        if document.get("format") != SEAL_FORMAT or document.get("format_version") != 1 or \
                not isinstance(listed, dict):
            raise ValueError("not a version 1 run seal")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StoreError(f"run {run_id}: its seal cannot be read ({exc})") from None
    if document.get("run_id") != run_id:
        raise StoreError(f"run {run_id}: its seal is run {document.get('run_id')}'s")
    files = run_files(path)
    added, missing = sorted(set(files) - set(listed)), sorted(set(listed) - set(files))
    if added or missing:
        raise StoreError(f"run {run_id}: changed after it was sealed: " + "; ".join(
            f"{what} {names[0]}" + (f" (and {len(names) - 1} more)" if names[1:] else "")
            for what, names in (("added", added), ("missing", missing)) if names))
    for rel, file in files.items():
        entry = listed[rel] if isinstance(listed[rel], dict) else {}
        digest = rel in CORE or (full and "sha256" in entry)
        if describe_file(file, digest) != {k: v for k, v in entry.items() if digest or k != "sha256"}:
            raise StoreError(f"run {run_id}: {rel} changed after the run was sealed")


class Run:
    """An open run: append records with write(), then close(), which seals it."""

    def __init__(self, path, writer):
        self.path, self.writer = path, writer
        self.run_id = writer.run_id

    def write(self, record):
        return self.writer.write(record)

    def close(self):
        self.writer.close()
        seal(self.path, self.run_id)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Store:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.runs_dir = self.root / "runs"
        self.index_path = self.root / "index.sqlite"
        self.refused = {}       # the last merge's runs that were not copied, each with the reason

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
        write_json(path / OPEN, {"pid": os.getpid(), "started_at": started_at})
        writer = records.RecordWriter(path / "records.jsonl", run_id)
        writer.write(hello)
        if body is not None:
            write_json(path / "plan.json", writer.write(body))
        write_json(path / "env.json", {"started_at": started_at, "fingerprint": hello["fingerprint"],
                                       "harness": hello["harness"], "toolchain": hello["toolchain"]})
        return Run(path, writer)

    def run_ids(self):
        """The store's runs, by id; a hidden folder (a merge's copy that is not in place yet) is none."""
        return sorted(p.name for p in self.runs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")) \
            if self.runs_dir.is_dir() else []

    def state(self, run_id):
        """`sealed`, `unsealed` (written before runs were sealed) or `open` (not closed)."""
        return state_of(self.runs_dir / run_id)

    def read_run(self, run_id, full=False):
        """The records of a closed run, checked: every record and the stream; the run's id, which is its folder's
        name and the one its plan (or, without one, its hello), fingerprint and start time give; plan.json, which is
        its plan record; and, when it is sealed, its seal (with `full`, every file re-hashed). StoreError for a run
        that is not closed or fails a check, records.RecordError for a record or stream that breaks the format."""
        path = self.runs_dir / run_id
        state = state_of(path)
        if state == "open":
            raise StoreError(f"run {run_id} is not closed: it is still being written, or its writer was interrupted")
        recs = records.read(path / "records.jsonl")
        hello, plan = recs[0], recs[1] if len(recs) > 1 and recs[1]["kind"] == "plan" else None
        try:
            env = json.loads((path / "env.json").read_text(encoding="utf-8"))
            started_at = env["started_at"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StoreError(f"run {run_id}: its env.json cannot be read ({exc})") from None
        identity = {k: v for k, v in plan.items() if k not in ("run_id", "seq")} if plan is not None else \
            {k: hello.get(k) for k in ("engine", "bundle_hash", "run_kind")}
        derived = run_id_for(identity, hello.get("fingerprint"), started_at)
        if not hello["run_id"] == run_id == derived:
            raise StoreError(f"run {run_id}: its records are run {hello['run_id']}'s, and its plan, fingerprint and "
                             f"start time give the id {derived}: it was changed after it was written")
        plan_file = path / "plan.json"
        if (plan is not None) != plan_file.is_file():
            raise StoreError(f"run {run_id}: " + ("plan.json is missing" if plan is not None else
                                                  "plan.json is there, and the run has no plan record"))
        if plan is not None:
            try:
                filed = json.loads(plan_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise StoreError(f"run {run_id}: its plan.json cannot be read ({exc})") from None
            if filed != plan:
                raise StoreError(f"run {run_id}: plan.json differs from the run's plan record")
        if state == "sealed":
            check_seal(path, run_id, full)
        return recs

    def scan(self, full=False):
        """Every run of the store read and checked, each on its own: ({run id: (state, records, env)} for the runs
        that pass, {run id: (state, problem)} for the rest)."""
        good, bad = {}, {}
        for run_id in self.run_ids():
            state = self.state(run_id)
            try:
                recs = self.read_run(run_id, full)
                env = json.loads((self.runs_dir / run_id / "env.json").read_text(encoding="utf-8"))
                good[run_id] = (state, recs, env)
            except (StoreError, records.RecordError, OSError, ValueError, KeyError, TypeError) as exc:
                bad[run_id] = (state, str(exc))
        return good, bad

    def rebuild_index(self):
        """Regenerate index.sqlite from runs/ and return the number of runs indexed: every run that reads and
        checks, each file of a sealed one re-hashed. The others are in the index's `problems` (problems()), each with
        its reason, and do not stop the rest. A failed rebuild leaves the old index and no temporary file."""
        self.root.mkdir(parents=True, exist_ok=True)
        good, bad = self.scan(full=True)
        handle, name = tempfile.mkstemp(prefix="index.sqlite.", suffix=".tmp", dir=self.root)
        os.close(handle)
        tmp = pathlib.Path(name)
        try:
            con = sqlite3.connect(tmp)
            try:
                con.executescript(INDEX_TABLES)
                con.execute(f"PRAGMA user_version = {INDEX_VERSION}")
                for run_id, (state, recs, env) in good.items():
                    self.index_run(con, run_id, state, recs, env)
                con.executemany("INSERT INTO problems VALUES (?,?,?)",
                                [(run_id, state, problem) for run_id, (state, problem) in bad.items()])
                con.commit()
            finally:
                con.close()
            os.replace(tmp, self.index_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return len(good)

    def index_run(self, con, run_id, state, recs, env):
        hello = recs[0]
        kinds = [r["kind"] for r in recs]
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, env["started_at"], hello["engine"], hello["run_kind"], hello["bundle_hash"],
                     hello["fingerprint"]["chip"], hello["fingerprint"]["os_build"], hello["harness"], len(recs),
                     kinds.count("sample"), kinds.count("error"), state))
        for r in recs:
            if r["kind"] == "result":
                cmp, op = r.get("comparison", {}), r["operating_point"]   # a content point has no prompt_tokens
                ci = r.get("ci", {})                                      # a result of fewer than 3 runs has none
                con.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (run_id, r["engine"], r["workload"], op.get("prompt_tokens"), op["generate_tokens"],
                             r["metric"], r["unit"], r["n_runs"], r["mean"], r["p50"], r["p90"], r["p99"],
                             ci.get("low"), ci.get("high"), ci.get("level"), cmp.get("baseline"), cmp.get("ratio"),
                             cmp.get("verdict"), r.get("arm"), cmp.get("baseline_arm"), op.get("prompt_set"),
                             op.get("content_type")))
            elif r["kind"] == "evidence":
                shares = r.get("shares", {})
                con.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?)",
                            (run_id, r["level"], r["source"], r["engine"], r["function"], r.get("control"),
                             shares.get("neural_engine"), shares.get("gpu"), shares.get("cpu")))
            elif r["kind"] == "error":
                con.execute("INSERT INTO errors VALUES (?,?,?)", (run_id, r["error"], r["message"]))

    def current(self):
        """Whether index.sqlite is this version's and holds the store's runs as they are now, each in its state."""
        if not self.index_path.exists():
            return False
        con = sqlite3.connect(self.index_path)
        try:
            if con.execute("PRAGMA user_version").fetchone()[0] != INDEX_VERSION:
                return False
            indexed = dict(con.execute("SELECT run_id, state FROM runs UNION ALL SELECT run_id, state FROM problems"))
        except sqlite3.Error:
            return False
        finally:
            con.close()
        return indexed == {run_id: self.state(run_id) for run_id in self.run_ids()}

    def query(self, sql):
        """The rows of a query on the index, which is rebuilt first when it is not current()."""
        if not self.run_ids():
            return []
        if not self.current():
            self.rebuild_index()
        con = sqlite3.connect(self.index_path)
        try:
            return con.execute(sql).fetchall()
        finally:
            con.close()

    def list(self):
        """One row per run that reads and checks: id, start time, engine, run kind, chip, OS build, record, sample and
        error counts, and its state (`sealed`, or `unsealed` for a run written before runs were sealed)."""
        return self.query("SELECT run_id, started_at, engine, run_kind, chip, os_build, records, samples, errors, "
                          "state FROM runs ORDER BY started_at, run_id")

    def problems(self):
        """(run id, state, problem) of each run the index leaves out: one that is not closed (`open`), and one that
        fails a check, by the last rebuild."""
        return self.query("SELECT run_id, state, problem FROM problems ORDER BY run_id")

    def merge(self, source):
        """Copy the runs of another store that this one lacks and return how many; identical runs are skipped, and a
        run that differs between the two stops the merge before anything is copied. A run of the other store that is
        not closed or fails its checks (every file of a sealed one re-hashed) is not copied: `refused` names each
        with the reason. A run is copied aside and renamed into place, so an interrupted merge leaves no partial
        run."""
        other = Store(source)
        self.refused = {}
        good, bad = other.scan(full=True)
        self.refused = {run_id: problem for run_id, (_, problem) in bad.items()}
        todo = []
        for run_id in other.run_ids():
            src, dst = other.runs_dir / run_id, self.runs_dir / run_id
            if dst.exists():
                if not same_tree(src, dst):
                    raise StoreError(f"run {run_id} differs between {other.root} and {self.root}")
                self.refused.pop(run_id, None)      # here already, as it is there
            elif run_id in good:
                todo.append(run_id)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        for run_id in todo:
            src = other.runs_dir / run_id
            aside = pathlib.Path(tempfile.mkdtemp(prefix=f".{run_id}.", suffix=".merging", dir=self.runs_dir))
            try:
                copy = aside / run_id
                shutil.copytree(src, copy, symlinks=True)
                if not same_tree(src, copy):
                    raise StoreError(f"run {run_id} changed in {other.root} while it was copied")
                os.rename(copy, self.runs_dir / run_id)
            finally:
                shutil.rmtree(aside, ignore_errors=True)
        self.rebuild_index()
        return len(todo)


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
    """`soliton store list | rebuild | merge`: status 1 when a run fails its checks or a merge refuses one, each named
    with its reason, after the rest of the store was listed, indexed or merged. A run that is not closed is listed as
    such and is no failure of `list` or `rebuild`."""
    store = Store(args.store)
    try:
        if args.action == "list":
            rows = store.list()
            for row in rows:
                print("  ".join(str(v) for v in row))
            print(f"{len(rows)} runs in {store.root}" + unsealed(rows))
        elif args.action == "rebuild":
            print(f"indexed {store.rebuild_index()} runs in {store.index_path}")
        else:
            print(f"copied {store.merge(args.source)} runs from {args.source} into {store.root}")
            for _, problem in sorted(store.refused.items()):
                print(f"error: not copied from {args.source}: {problem}")
        failed = bool(store.refused)
        for _, state, problem in store.problems():
            print(f"{'note' if state == 'open' else 'error'}: {problem}")
            failed = failed or state != "open"
    except (StoreError, records.RecordError) as exc:
        print(f"error: {exc}")
        return 1
    return 1 if failed else 0


def unsealed(rows):
    count = sum(row[-1] == "unsealed" for row in rows)
    return f" ({count} unsealed: written before runs were sealed)" if count else ""
