"""Composite markers (ADR-002, 04-tracing.md, kb/mlx/composite-markers.md). A model package declares a core, such as
mlx-lm's gated_delta_update, as a composite; while capture() is active its calls run as one `mx.fast.metal_kernel`
node with a versioned name and a JSON attribute payload, which the export callback records as a single CustomKernel,
and otherwise the stock function runs. A marker kernel is traced, never compiled or executed (EXP-0014)."""
import contextlib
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
def capture():
    """Marked calls record markers while this is active; compile must be off, or compiled helpers hide them."""
    mx.disable_compile()
    _capture.append(True)
    try:
        yield
    finally:
        _capture.pop()
        if not _capture:
            mx.enable_compile()


def capturing():
    return bool(_capture)


@dataclass
class CompositeMarker:
    """`function` (dotted path) is called as `module.attribute` by the MLX definition. Its first `required` inputs
    are arrays; the remaining ones may be absent (None), which the payload records. `output_types(*inputs)` gives each
    output's (shape, dtype); `check_call(args, kwargs)` returns why a call is outside the composite, or None."""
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
    check_call: Callable | None = None

    @property
    def kernel_name(self):
        return f"composite_{self.composite.removeprefix('soliton.')}_v{self.version}"

    def payload(self, n):
        return json.dumps({"composite": self.composite, "version": self.version, "inputs": list(self.inputs[:n]),
                           **self.attrs}, sort_keys=True)

    def kernel(self, n):
        return mx.fast.metal_kernel(name=self.kernel_name, input_names=list(self.inputs[:n]),
                                    output_names=list(self.outputs), source=SOURCE + self.payload(n))

    def mark(self, stock):
        def marked(*args, **kwargs):
            if not capturing():
                return stock(*args, **kwargs)
            if self.check_call is not None and (problem := self.check_call(args, kwargs)):
                raise MarkerError(f"{self.kernel_name}: {problem}")
            arrays = list(args[:len(self.inputs)])
            while len(arrays) > self.required and arrays[-1] is None:
                arrays.pop()
            if len(arrays) < self.required or any(a is None for a in arrays):
                raise MarkerError(f"{self.kernel_name}: inputs {', '.join(self.inputs[:self.required])} must be arrays "
                                  "during capture (state shims make every state an input)")
            types = self.output_types(*arrays)
            return tuple(self.kernel(len(arrays))(inputs=arrays, output_shapes=[s for s, _ in types],
                                                  output_dtypes=[d for _, d in types], grid=(1, 1, 1),
                                                  threadgroup=(1, 1, 1)))
        return marked

    def override(self):
        name = self.composite.removeprefix("soliton.")
        return Override(f"composite:{name}", f"keeps {self.function} as one {self.composite} node in captures",
                        self.module, self.attribute, self.mark, self.parity_test)

    def declaration(self):
        return {"composite": self.composite, "version": self.version, "function": self.function, "attrs": self.attrs,
                "parity_test": self.parity_test}
