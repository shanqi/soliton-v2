"""Schema conformance: each schema is valid, accepts its valid fixtures, and rejects each invalid fixture for
the reason recorded in that directory's expected.json."""
import json
import math
import pathlib

import jsonschema
import pytest
import yaml

SCHEMAS = pathlib.Path(__file__).resolve().parents[2] / "schemas"
FIXTURES = SCHEMAS / "fixtures"
# $defs that several schemas carry; each copy must stay identical.
SHARED = {"sha256", "name", "version", "revision", "dtype", "dim", "shape", "fraction", "count", "state_kind",
          "layers", "fidelity_mode", "engine", "workload", "thermal_state", "fingerprint", "units", "content_type",
          "prompt_set_revision", "prompt_set_name", "content_prompt_id"}


class NonFinite(ValueError):
    pass


def reject_constant(token):
    raise NonFinite(f"non-finite number {token}")


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise NonFinite(f"non-finite number {value}")
    for item in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        finite(item)
    return value


def load(path):
    """The documents in a fixture: one per .json or .yaml file, one per line of a .jsonl file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line, parse_constant=reject_constant) for line in text.splitlines() if line.strip()]
    if path.suffix == ".yaml":
        return [finite(yaml.safe_load(text))]
    return [json.loads(text, parse_constant=reject_constant)]


def schema_files():
    return sorted(SCHEMAS.glob("*.v1.schema.json"))


def schema_name(path):
    return path.name.split(".")[0]


def validator(name):
    return jsonschema.Draft202012Validator(json.loads((SCHEMAS / f"{name}.v1.schema.json").read_text()))


def flatten(errors):
    for error in errors:
        yield error
        yield from flatten(error.context)


def pointer(error):
    return "".join(f"/{part}" for part in error.absolute_path)


def fixtures(kind):
    return [pytest.param(d.name, f, id=f"{d.name}/{f.name}")
            for d in sorted((FIXTURES / kind).iterdir()) for f in sorted(d.iterdir()) if f.name != "expected.json"]


@pytest.mark.parametrize("path", schema_files(), ids=lambda p: p.name)
def test_schema_is_valid(path):
    schema = json.loads(path.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"] == f"urn:soliton:schema:{schema_name(path)}:v1"


@pytest.mark.parametrize("name, path", fixtures("valid"))
def test_valid_fixture_is_accepted(name, path):
    check = validator(name)
    for document in load(path):
        errors = [f"{pointer(e) or '/'}: {e.message}" for e in check.iter_errors(document)]
        assert not errors, errors


@pytest.mark.parametrize("name, path", fixtures("invalid"))
def test_invalid_fixture_is_rejected_for_its_reason(name, path):
    expected = json.loads((path.parent / "expected.json").read_text())[path.name]
    if "load" in expected:
        with pytest.raises(NonFinite):
            load(path)
        return
    (document,) = load(path)
    found = {(pointer(e), e.validator) for e in flatten(validator(name).iter_errors(document))}
    assert found, "the fixture is valid"
    assert (expected["path"], expected["keyword"]) in found, sorted(found)


def test_every_schema_has_fixtures_and_expectations():
    names = {schema_name(p) for p in schema_files()}
    for kind in ("valid", "invalid"):
        assert {d.name for d in (FIXTURES / kind).iterdir()} == names
    for d in (FIXTURES / "invalid").iterdir():
        listed = set(json.loads((d / "expected.json").read_text()))
        present = {f.name for f in d.iterdir()} - {"expected.json"}
        assert present and listed == present, d.name


def test_shared_definitions_agree():
    first = {}
    for path in schema_files():
        for key, definition in json.loads(path.read_text())["$defs"].items():
            if key in SHARED:
                origin, kept = first.setdefault(key, (path.name, definition))
                assert definition == kept, f"$defs/{key} differs between {origin} and {path.name}"
