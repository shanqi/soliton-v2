"""P11's packaging for Core ML (10-backends.md): one multifunction package per template instance, holding that
instance's function from every entry point (`decode`, `prefill`, …), each emitted from the same weights, so the
package stores each weight once (coremltools deduplicates identical constants); the package compiles to `.mlmodelc` at
a stable path, where Core ML's specialization cache, keyed by path, survives launches. Each is built beside its path
and replaces what is there only once it is whole."""
import contextlib
import pathlib
import shutil
import tempfile

import coremltools as ct

from .emit import EmitError, convert, emit


def _aside(path, suffix):
    """`path`, which must end in `suffix`, and the path it is built at first."""
    path = pathlib.Path(path)
    if path.suffix != suffix:
        raise EmitError(f"{path}: the path must end in {suffix}")
    partial = path.with_name(f"{path.stem}.partial{suffix}")
    shutil.rmtree(partial, ignore_errors=True)
    return path, partial


def _replace(path, partial):
    """`partial` in `path`'s place: the old one moves aside first, so only two renames apart is nothing there."""
    old = path.with_name(f"{path.stem}.old{path.suffix}")
    shutil.rmtree(old, ignore_errors=True)
    if path.exists():
        path.rename(old)
    partial.rename(path)
    shutil.rmtree(old, ignore_errors=True)
    return path


@contextlib.contextmanager
def _temporary_files_in(directory):
    """coremltools' own temporary packages made in `directory`, which goes with them: it removes them only when the
    process exits (about 40 GB over the 27B's packages)."""
    saved, tempfile.tempdir = tempfile.tempdir, str(directory)
    try:
        yield
    finally:
        tempfile.tempdir = saved


def package(entries, name, weights, path, instance=None, precision="fp16", states="mlstate"):
    """The multifunction package at `path` (….mlpackage) for function `name` (for `instance`): `entries` maps each
    entry point's name (the function's name in the package) to its lowered module. Returns the path."""
    path, partial = _aside(path, ".mlpackage")
    try:
        with tempfile.TemporaryDirectory() as scratch, _temporary_files_in(scratch):
            desc = ct.utils.MultiFunctionDescriptor()
            for entry, module in entries.items():
                single = pathlib.Path(scratch) / f"{entry}.mlpackage"
                convert(emit(module, name, weights, instance, precision, states), precision, load=False, path=single)
                desc.add_function(str(single), src_function_name="main", target_function_name=entry)
            desc.default_function_name = next(iter(entries))
            ct.utils.save_multifunction(desc, str(partial))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return _replace(path, partial)


def compile_package(path, destination=None):
    """The package compiled to `.mlmodelc`, at `destination` (….mlmodelc; beside the package by default). Returns its
    path."""
    path = pathlib.Path(path)
    destination, partial = _aside(destination or path.with_suffix(".mlmodelc"), ".mlmodelc")
    try:
        ct.models.utils.compile_model(str(path), str(partial))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return _replace(destination, partial)
