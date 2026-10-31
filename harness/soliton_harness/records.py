"""Harness records: one JSON object per line, validated against schemas/soliton-record.v1.schema.json.

Strict: unknown kinds and keys, booleans used as numbers, non-finite numbers and duplicate keys are
rejected, and a stream starts with its one `hello` record, keeps one run id and numbers its records
0, 1, 2, ... A writer never reopens an existing stream, so records are only ever appended.
"""
import functools
import json
import math
import os
import pathlib

import jsonschema

SCHEMA = "soliton-record.v1.schema.json"


class RecordError(ValueError):
    """A record, or a stream of records, that breaks the record format."""


def schemas_dir():
    """The shared schemas: $SOLITON_SCHEMAS, else the schemas/ directory of this working copy."""
    configured = os.environ.get("SOLITON_SCHEMAS")
    return pathlib.Path(configured) if configured else pathlib.Path(__file__).resolve().parents[2] / "schemas"


@functools.cache
def validator():
    schema = json.loads((schemas_dir() / SCHEMA).read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def check_finite(value, where=""):
    if isinstance(value, float) and not math.isfinite(value):
        raise RecordError(f"{where or '/'}: non-finite number {value}")
    if isinstance(value, dict):
        for key, item in value.items():
            check_finite(item, f"{where}/{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            check_finite(item, f"{where}/{i}")


def validate(record):
    """Raise RecordError naming the first problem if `record` is not a valid record."""
    if not isinstance(record, dict):
        raise RecordError("a record is a JSON object")
    check_finite(record)
    error = jsonschema.exceptions.best_match(validator().iter_errors(record))
    if error is not None:
        where = "".join(f"/{part}" for part in error.absolute_path) or "/"
        raise RecordError(f"{where}: {error.message}")


def reject_constant(token):
    raise RecordError(f"non-finite number {token}")


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise RecordError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def loads(text):
    """Parse and validate one record."""
    try:
        record = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)
    except json.JSONDecodeError as exc:
        raise RecordError(f"not JSON: {exc.msg}") from None
    validate(record)
    return record


def dumps(record):
    """Validate one record and serialize it as a single line."""
    validate(record)
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def check_order(count, run_id, record):
    """Check `record` as record number `count` of a stream whose hello carried `run_id`."""
    if count == 0:
        if record["kind"] != "hello":
            raise RecordError(f"a stream starts with a hello record, not {record['kind']}")
    elif record["kind"] == "hello":
        raise RecordError("a stream has exactly one hello record")
    elif record["run_id"] != run_id:
        raise RecordError(f"run id {record['run_id']} differs from the stream's {run_id}")
    if record["seq"] != count:
        raise RecordError(f"seq {record['seq']} where {count} was expected")


def read(path):
    """Every record of a stream file, each validated and the stream checked as a whole."""
    path = pathlib.Path(path)
    records = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            try:
                if not line.strip():
                    raise RecordError("blank line")
                record = loads(line)
                check_order(len(records), records[0]["run_id"] if records else None, record)
            except RecordError as exc:
                raise RecordError(f"{path}:{number}: {exc}") from None
            records.append(record)
    if not records:
        raise RecordError(f"{path}: no records")
    return records


class RecordWriter:
    """Writes one run's stream: fills in `run_id` and `seq`, validates, and syncs each record to disk."""

    def __init__(self, path, run_id):
        self.path, self.run_id, self.count = pathlib.Path(path), run_id, 0
        self.file = open(self.path, "x", encoding="utf-8")  # never reopen or truncate a stream

    def write(self, record):
        record = {**record, "run_id": self.run_id, "seq": self.count}
        line = dumps(record)
        check_order(self.count, self.run_id, record)
        self.file.write(line + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.count += 1
        return record

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
