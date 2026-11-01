"""Composite markers (ADR-002, 04-tracing.md, kb/mlx/composite-markers.md). A model package declares a core, such as
mlx-lm's gated_delta_update, as a composite; while capture() is active its calls run as one `mx.fast.metal_kernel`
node with a versioned name and a JSON attribute payload, which the export callback records as a single CustomKernel,
and otherwise the stock function runs. A marker kernel is traced, never compiled or executed (EXP-0014)."""
import contextlib
import importlib
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field

import mlx.core as mx

from soliton.authoring import Override

SOURCE = "/* composite marker; traced, never executed */\n// "
_capture = []


class MarkerError(RuntimeError):
    """A marked call that the composite cannot stand for."""


@contextlib.contextmanager
def capture(record=True):
    """Compile is off while this is active, or compiled helpers would hide the graph, and on again when the outermost
    capture ends. With `record`, marked calls record markers (a marked output evaluated during capture is NaN);
    without, they run the stock function, as a composite's reference trace needs."""
    mx.disable_compile()
    _capture.append(record)
    try:
        yield
    finally:
        _capture.pop()
        if not _capture:
            mx.enable_compile()


def capturing():
    return bool(_capture) and _capture[-1]


@dataclass
class CompositeMarker:
    """`function` (dotted path) is called as `module.attribute` by the MLX definition. A marked call is bound to the
    stock function's signature, positional or keyword alike: its first `required` inputs are arrays, the remaining
    ones may be absent (None), which the payload records; the parameters in `ignored` change how the stock function
    computes, never what; any other parameter must keep its default. `output_types(*inputs)` gives each output's
    (shape, dtype)."""
    composite: str
    version: int
    function: str
    module: object
    attribute: str
    inputs: tuple
    required: int
    outputs: tuple
    output_types: Callable
    parity_test: str
    attrs: dict = field(default_factory=dict)
    ignored: tuple = ()

    def stock_signature(self):
        module, _, name = self.function.rpartition(".")
        return inspect.signature(getattr(importlib.import_module(module), name))

    @property
    def kernel_name(self):
        return f"composite_{self.composite.removeprefix('soliton.')}_v{self.version}"

    def payload(self, n):
        return json.dumps({"composite": self.composite, "version": self.version, "inputs": list(self.inputs[:n]),
                           **self.attrs}, sort_keys=True)

    def kernel(self, n):
        return mx.fast.metal_kernel(name=self.kernel_name, input_names=list(self.inputs[:n]),
                                    output_names=list(self.outputs), source=SOURCE + self.payload(n))

    def bind(self, signature, args, kwargs):
        """The call's composite inputs, in order and without trailing absent ones; MarkerError when the call is
        outside the composite."""
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError as e:
            raise MarkerError(f"{self.kernel_name}: {e}") from None
        for name, p in signature.parameters.items():
            value = bound.arguments.get(name, p.default)
            if name in self.inputs or name in self.ignored or value is p.default:
                continue
            try:
                kept = bool(value == p.default)
            except (TypeError, ValueError):           # an array, say: never the default
                kept = False
            if not kept:
                raise MarkerError(f"{self.kernel_name}: {name}={value!r} changes what the composite computes")
        arrays = [bound.arguments.get(name, signature.parameters[name].default) for name in self.inputs]
        while len(arrays) > self.required and arrays[-1] is None:
            arrays.pop()
        if any(a is None for a in arrays) or len(arrays) < self.required:
            missing = [n for n, a in zip(self.inputs, arrays, strict=False) if a is None]
            raise MarkerError(f"{self.kernel_name}: inputs {', '.join(missing)} must be arrays during capture "
                              "(state shims make every state an input)")
        return arrays

    def mark(self, stock):
        signature = self.stock_signature()

        def marked(*args, **kwargs):
            if not capturing():
                return stock(*args, **kwargs)
            arrays = self.bind(signature, args, kwargs)
            types = self.output_types(*arrays)
            return tuple(self.kernel(len(arrays))(inputs=arrays, output_shapes=[s for s, _ in types],
                                                  output_dtypes=[d for _, d in types], grid=(1, 1, 1),
                                                  threadgroup=(1, 1, 1), init_value=float("nan")))
        return marked

    def override(self):
        name = self.composite.removeprefix("soliton.")
        return Override(f"composite:{name}", f"keeps {self.function} as one {self.composite} node in captures",
                        self.module, self.attribute, self.mark, self.parity_test)

    def declaration(self):
        return {"composite": self.composite, "version": self.version, "function": self.function, "attrs": self.attrs,
                "parity_test": self.parity_test}
