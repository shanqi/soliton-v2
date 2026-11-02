"""The Core ML back end (10-backends.md): P11's emitter, the conversion of what it emits, and its packaging."""
from .emit import EmitError, convert, emit, names
from .package import compile_package, package

__all__ = ["EmitError", "compile_package", "convert", "emit", "names", "package"]
