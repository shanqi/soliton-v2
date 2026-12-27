"""Capture (04-tracing.md): one callable traced with MLX's export callback, as its stream of events. Parameters enter
as keyword inputs named by their dotted paths, so constants hold only true literals and nothing needs its weights
loaded; compile is off, so helpers that ran compiled earlier stay plain primitives (EXP-0010); and the default device
is the GPU, where MLX keeps RMSNorm, RoPE and attention fused (on the CPU they decompose, EXP-0011)."""
import contextlib
from dataclasses import dataclass
from importlib.metadata import version

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from . import markers

DEVICES = {"gpu": mx.gpu, "cpu": mx.cpu}


@dataclass
class Capture:
    """A trace's events, the device it was captured on and the MLX version that captured it."""
    events: list
    device: str
    mlx: str


@contextlib.contextmanager
def default_device(name):
    previous = mx.default_device()
    mx.set_default_device(DEVICES[name])
    try:
        yield
    finally:
        mx.set_default_device(previous)


def capture(fn, args, params, device="gpu", record=True):
    """The events of fn(*args, **params). With `record`, composite markers record their nodes; without, marked calls
    run the stock function (a composite's reference, or the unmarked trace)."""
    events = []
    with default_device(device), markers.capture(record):
        mx.export_function(events.append, fn, *args, **params)
    return Capture(events, device, version("mlx"))


def run(fn, args, params, device="gpu"):
    """fn(*args, **params) evaluated as it is traced (compile off, markers running the stock function, on `device`): the
    MLX run a trace's replay must equal bit for bit. Returns its outputs as a list."""
    with default_device(device), markers.capture(record=False):
        out = fn(*args, **params)
        out = list(out) if isinstance(out, tuple | list) else [out]
        mx.eval(out)
    return out


def settle(model):
    """Evaluate the arrays the model's modules hold besides their parameters, such as rotary frequencies computed when
    a layer is built: MLX builds them lazily, and one not yet evaluated would trace as the ops that make it instead of
    the constant it is."""
    mx.eval([value for module in model.modules() for key, value in module.items()
             if isinstance(value, mx.array) and not module.valid_parameter_filter(module, key, value)])


def with_parameters(module, prefix, fn):
    """fn, taking `module`'s parameters as keyword arguments named by their paths (`prefix` + the module's own dotted
    path): they are installed for the call and the module's own arrays restored after it."""
    def call(*args, **params):
        saved = tree_flatten(module.parameters())
        module.update(tree_unflatten([(path.removeprefix(prefix), a) for path, a in params.items()]))
        try:
            return fn(*args)
        finally:
            module.update(tree_unflatten(saved))
    return call


def parameters(module, prefix):
    """The module's parameters by their paths (`prefix` + its own dotted path), as with_parameters takes them."""
    return {prefix + path: a for path, a in tree_flatten(module.parameters())}
