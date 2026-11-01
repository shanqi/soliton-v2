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


@functools.cache
def validator(name):
    schema = json.loads((schemas_dir() / f"{name}.v1.schema.json").read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def first_error(name, document):
    """The most relevant violation of schema `name` as "<pointer>: <message>", or None if `document` is valid."""
    error = jsonschema.exceptions.best_match(validator(name).iter_errors(document))
    if error is None:
        return None
    return ("".join(f"/{part}" for part in error.absolute_path) or "/") + f": {error.message}"
