"""Benchmark matrices (`harness/matrices/*.yaml`, schema `soliton-matrix` v1): engines × models × workloads.

`soliton bench --matrix` loads one and expands it, model by model, into the arms of a run plan. A model is a bundle
path, read relative to the current directory and then to the matrix file's directory. The baseline is the matrix's
`baseline` engine, else `mlx/gpu` when the matrix lists it; `mlx/gpu` runs the checkpoint the bundle was converted
from.
"""
import hashlib
import json
import pathlib

import yaml

from . import schemas


class MatrixError(ValueError):
    """A matrix file that is not a valid soliton-matrix v1 document."""


def load(path):
    """The matrix at `path`, validated, with its SHA-256 over the document as loaded."""
    path = pathlib.Path(path)
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise MatrixError(f"{path}: {exc}") from None
    error = schemas.first_error("soliton-matrix", document) if isinstance(document, dict) else "/: not a mapping"
    if error is not None:
        raise MatrixError(f"{path}: {error}")
    for workload in document.get("success_bars", {}):
        if workload not in document["workloads"]:
            raise MatrixError(f"{path}: a success bar for {workload}, which the matrix does not run")
    baseline = document.get("baseline")
    if baseline is not None and baseline not in document["engines"]:
        raise MatrixError(f"{path}: baseline {baseline} is not one of the matrix's engines")
    digest = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return document, "sha256:" + digest


def baseline_engine(document):
    """The engine every other engine is compared with, or None when the matrix runs one engine."""
    if document.get("baseline"):
        return document["baseline"]
    if len(document["engines"]) < 2:
        return None
    return "mlx/gpu" if "mlx/gpu" in document["engines"] else document["engines"][0]


def model_path(model, matrix_path):
    """A matrix model's bundle directory: relative to the current directory, else to the matrix file's."""
    for candidate in (pathlib.Path(model), pathlib.Path(matrix_path).parent / model):
        if candidate.is_dir():
            return candidate
    raise MatrixError(f"no bundle {model} in the current directory or beside {matrix_path}")
