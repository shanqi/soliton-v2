"""soliton_harness.records: strict records and streams."""
import json
import pathlib

import pytest

from soliton_harness import records, schemas

FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "schemas" / "fixtures"
RUN = FIXTURES / "valid" / "soliton-record" / "run.jsonl"
RUN_ID = "00112233aabbccdd"


def fixture_records():
    return [json.loads(line) for line in RUN.read_text().splitlines()]


def bare(record):
    return {k: v for k, v in record.items() if k not in ("run_id", "seq")}


def stream(tmp_path, lines):
    path = tmp_path / "records.jsonl"
    path.write_text("".join(line + "\n" for line in lines))
    return path


def test_the_valid_stream_reads_back():
    kinds = [r["kind"] for r in records.read(RUN)]
    assert kinds == ["hello", "plan", "sample", "result", "evidence", "evidence", "partial", "error"]


@pytest.mark.parametrize("path", sorted(p for p in (FIXTURES / "invalid" / "soliton-record").iterdir()
                                         if p.name != "expected.json"), ids=lambda p: p.name)
def test_every_invalid_record_fixture_is_refused(path):
    with pytest.raises(records.RecordError):
        records.loads(path.read_text())


@pytest.mark.parametrize("text, message", [
    ('{"kind": "partial", "kind": "error"}', "duplicate key 'kind'"),
    ("[1, 2]", "a record is a JSON object"),
    ('{"kind": "partial", "run_id": "3f2a9c1e7b6d5a40", "seq": 6, "completed": NaN, "message": "x"}',
     "non-finite number NaN"),
    ("not json", "not JSON"),
])
def test_malformed_lines_are_refused(text, message):
    with pytest.raises(records.RecordError, match=message):
        records.loads(text)


@pytest.mark.parametrize("edit, message", [
    (lambda rs: rs[1:], r"records.jsonl:1: a stream starts with a hello record, not plan"),
    (lambda rs: [rs[0], rs[2]], r"records.jsonl:2: seq 2 where 1 was expected"),
    (lambda rs: [rs[0], {**rs[1], "run_id": RUN_ID}], r"records.jsonl:2: run id 00112233aabbccdd differs"),
    (lambda rs: [rs[0], {**rs[0], "seq": 1}], r"records.jsonl:2: a stream has exactly one hello record"),
], ids=["no-hello-first", "seq-gap", "run-id-change", "second-hello"])
def test_stream_order_is_checked(tmp_path, edit, message):
    path = stream(tmp_path, [json.dumps(r) for r in edit(fixture_records())])
    with pytest.raises(records.RecordError, match=message):
        records.read(path)


def test_blank_lines_and_empty_streams_are_refused(tmp_path):
    lines = [json.dumps(r) for r in fixture_records()[:2]]
    with pytest.raises(records.RecordError, match=r"records.jsonl:2: blank line"):
        records.read(stream(tmp_path, [lines[0], "", lines[1]]))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(records.RecordError, match="no records"):
        records.read(empty)


def test_the_writer_numbers_validates_and_appends(tmp_path):
    path = tmp_path / "records.jsonl"
    with records.RecordWriter(path, RUN_ID) as writer:
        for record in fixture_records():
            writer.write(bare(record))
    back = records.read(path)
    assert [r["seq"] for r in back] == list(range(8))
    assert {r["run_id"] for r in back} == {RUN_ID}


def test_the_writer_never_reopens_a_stream(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text("")
    with pytest.raises(FileExistsError):
        records.RecordWriter(path, RUN_ID)


def test_the_writer_refuses_bad_records_without_writing(tmp_path):
    hello, plan, _, result, *_ = (bare(r) for r in fixture_records())
    path = tmp_path / "records.jsonl"
    with records.RecordWriter(path, RUN_ID) as writer:
        writer.write(hello)
        before = path.read_text()
        with pytest.raises(records.RecordError, match="non-finite"):
            writer.write({**result, "mean": float("nan")})
        with pytest.raises(records.RecordError, match="notes"):
            writer.write({**plan, "notes": "free text"})
        with pytest.raises(records.RecordError, match="exactly one hello"):
            writer.write(hello)
        assert path.read_text() == before
        writer.write(plan)
    assert [r["seq"] for r in records.read(path)] == [0, 1]


def test_a_schemas_folder_that_is_not_there_is_named_with_where_it_is_read_from(tmp_path, monkeypatch):
    """The packages hold no copy of the schemas, so an install that is not editable finds none beside itself: the
    error says where they are read from, with the variable that names them."""
    monkeypatch.setenv("SOLITON_SCHEMAS", str(tmp_path / "missing"))
    schemas.validator.cache_clear()
    try:
        with pytest.raises(FileNotFoundError) as refused:
            records.validate(fixture_records()[0])
        message = str(refused.value)
        assert f"no schema soliton-record at {tmp_path / 'missing' / 'soliton-record.v1.schema.json'}" in message
        assert "$SOLITON_SCHEMAS" in message and "editable install" in message
    finally:
        schemas.validator.cache_clear()
