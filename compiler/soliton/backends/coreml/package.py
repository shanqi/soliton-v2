"""P11's packaging for Core ML (10-backends.md): one multifunction package per template instance, holding that
instance's function from every entry point (`decode`, `prefill`, …), each emitted from the same weights, so the
package stores each weight once (coremltools deduplicates identical constants); the package compiles to `.mlmodelc` at
a stable path, where Core ML's specialization cache, keyed by path, survives launches."""
import pathlib
import shutil
import tempfile

import coremltools as ct

from .emit import convert, emit


def package(entries, name, weights, path, instance=None, precision="fp16", states="mlstate"):
    """The multifunction package at `path` for function `name` (for `instance`): `entries` maps each entry point's name
    (the function's name in the package) to its lowered module. Returns the path."""
    path = pathlib.Path(path)
    shutil.rmtree(path, ignore_errors=True)
    with tempfile.TemporaryDirectory() as scratch:
        desc = ct.utils.MultiFunctionDescriptor()
        for entry, module in entries.items():
            single = pathlib.Path(scratch) / f"{entry}.mlpackage"
            model = convert(emit(module, name, weights, instance, precision, states), precision, load=False)
            model.save(str(single))
            desc.add_function(str(single), src_function_name="main", target_function_name=entry)
        desc.default_function_name = next(iter(entries))
        ct.utils.save_multifunction(desc, str(path))
    return path


def compile_package(path, destination=None):
    """The package compiled to `.mlmodelc`, at `destination` (beside the package by default). Returns its path."""
    path = pathlib.Path(path)
    destination = pathlib.Path(destination) if destination else path.with_suffix(".mlmodelc")
    shutil.rmtree(destination, ignore_errors=True)
    return pathlib.Path(ct.models.utils.compile_model(str(path), str(destination)))
