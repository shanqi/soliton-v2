"""What a model package gives the tracer (04-tracing.md): its block stack and, per block and shape, the step to trace;
the head; and, for a tiny config's composition check, the whole forward pass. Steps call the model's own modules with
the state shims; a package's plan is its `tracing` attribute."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Block:
    """One block of a component's stack: its index, its kind (as the spec's schedule names it), the prefix of its
    parameter paths and the module."""
    index: int
    kind: str
    prefix: str
    module: object


@dataclass
class Step:
    """A callable to trace, fn(*inputs, **params): `args` gives each input's (role, state, example array), `results`
    each output's (role, state), and `params` the parameters it reads, by path."""
    fn: Callable
    args: list
    results: list
    params: dict


class TracePlan(Protocol):
    def blocks(self, model) -> list:
        """The stack's blocks, in order."""

    def types(self, model) -> dict:
        """The dtypes mlx-lm computes in: {"hidden": …, <state role>: …} for the hidden states and each state."""

    def block_step(self, block, S, T, types) -> Step:
        """Block `block` over S new tokens with capacity T."""

    def head_step(self, model, S, types) -> Step:
        """The head over S positions: the final norm and the LM head."""

    def stack_step(self, model, S, T, types) -> Step:
        """The whole forward pass from embeddings to logits, through the shims (for the composition check)."""
