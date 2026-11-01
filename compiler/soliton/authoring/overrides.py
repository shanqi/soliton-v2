"""Authoring overrides (03-model-packages.md): a change to how the stock MLX definition computes, never to what. An
override replaces one attribute of the package's MLX module namespace, never a global; each ships a parity test
against the stock code and is listed in the spec. Overrides on the same attribute compose in order."""
import contextlib
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Override:
    """While installed, `module.attribute` is `replacement(stock)`."""
    name: str
    reason: str
    module: object
    attribute: str
    replacement: Callable
    parity_test: str

    def declaration(self):
        return {"name": self.name, "reason": self.reason, "parity_test": self.parity_test}


class _Namespace:
    def __init__(self, base, replaced):
        self._base, self._replaced = base, replaced

    def __getattr__(self, name):
        return self._replaced[name] if name in self._replaced else getattr(self._base, name)


def namespace_with(base, **replaced):
    """`base` (a module such as mlx.core) with some attributes replaced, for installing in one module's globals."""
    return _Namespace(base, replaced)


@contextlib.contextmanager
def installed(*overrides):
    """Install the overrides in order, and restore every stock attribute on exit."""
    saved = []
    try:
        for o in overrides:
            stock = getattr(o.module, o.attribute)
            saved.append((o.module, o.attribute, stock))
            setattr(o.module, o.attribute, o.replacement(stock))
        yield
    finally:
        for module, attribute, stock in reversed(saved):
            setattr(module, attribute, stock)
