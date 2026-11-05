"""What a model package gives the tracer (04-tracing.md): its block stack and, per block, shape and entry point, the
step to trace; the head; and, for a tiny config's composition check, the whole forward pass. Steps call the model's
own modules with the state shims; a package's plan is its `tracing` attribute, and a component authored from a
checkpoint of its own has a plan of its own (its ExtraComponent's `tracing`), which also loads that component's model.
A component's parameters are named by their paths in its model; one from a checkpoint of its own names that
checkpoint's tensors under the component's name (`mtp.fc.weight`), which the weight store holds them by."""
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

    def block_step(self, block, S, T, types, entry=None) -> Step:
        """Block `block` over S new tokens with capacity T, for entry point `entry` (most blocks compute the same for
        every entry point at a shape; the mtp drafter's reads another kind of hidden rows when drafting)."""

    def head_step(self, model, S, types) -> Step:
        """The head over S positions: the final norm and the LM head."""

    def stack_step(self, model, S, T, types, entry=None) -> Step:
        """The whole forward pass from embeddings to logits, through the shims (for the composition check)."""

    def load_model(self, directory, main) -> object:
        """For a component authored from a checkpoint of its own: its model for tracing, from that checkpoint (in
        `directory`) and `main`, mlx-lm's model of the main checkpoint."""
