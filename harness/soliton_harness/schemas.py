"""The shared JSON schemas (schemas/ in the working tree) and validation against them."""
import functools
import json
import os
import pathlib

import jsonschema


def schemas_dir():
    """$SOLITON_SCHEMAS, else the schemas/ directory of this working copy."""
    configured = os.environ.get("SOLITON_SCHEMAS")
    return pathlib.Path(configured) if configured else pathlib.Path(__file__).resolve().parents[2] / "schemas"


def schema_path(name):
    """The file of schema `name`. FileNotFoundError that says where the schemas are read from when it is not there:
    the packages hold no copy of them, so an install that is not editable (`make env` makes an editable one) finds
    none beside itself."""
    path = schemas_dir() / f"{name}.v1.schema.json"
    if not path.is_file():
        raise FileNotFoundError(f"no schema {name} at {path}: Soliton reads its schemas from $SOLITON_SCHEMAS, else "
                                "from schemas/ of the working copy it is installed from (an editable install, as "
                                "`make env` makes)")
    return path


@functools.cache
def validator(name):
    schema = json.loads(schema_path(name).read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def first_error(name, document):
    """The most relevant violation of schema `name` as "<pointer>: <message>", or None if `document` is valid."""
    error = jsonschema.exceptions.best_match(validator(name).iter_errors(document))
    if error is None:
        return None
    return ("".join(f"/{part}" for part in error.absolute_path) or "/") + f": {error.message}"
