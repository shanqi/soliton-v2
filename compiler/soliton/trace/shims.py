"""State shims (04-tracing.md, 06-state.md): stand-ins for mlx-lm's cache objects whose contents arrive as graph inputs
and leave as graph outputs. The model's own forward pass runs unchanged against them; every state is explicit, and the
position is an array, so one decode trace serves every position (EXP-0002, EXP-0011)."""
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache


class ShimError(RuntimeError):
    """A cache call the shims cannot stand in for."""


class StaticKV:
    """mlx-lm's KVCache protocol over fixed-capacity buffers (B, heads, T, head_dim): `offset` is an int32 array,
    update_and_fetch writes the new rows there and returns the whole buffers, and make_mask returns the host-built
    additive mask (B, 1, S, T), which hides the rows not yet written and, for a layer that attends over a sliding
    `window`, those that have left it. (mlx-lm's RotatingKVCache drops such rows instead; the attention is the
    same.)"""

    def __init__(self, keys, values, offset, mask, window=None):
        self.keys, self.values, self.offset, self.mask, self.window = keys, values, offset, mask, window

    def update_and_fetch(self, keys, values):
        self.keys = mx.slice_update(self.keys, keys, self.offset, axes=(2,))
        self.values = mx.slice_update(self.values, values, self.offset, axes=(2,))
        return self.keys, self.values

    def make_mask(self, n, return_array=False, window_size=None):
        if window_size != self.window:
            raise ShimError(f"the model asks for a mask with window {window_size}; the KV shim's host mask is built "
                            f"with window {self.window}")
        return self.mask


class StaticArrays(ArraysCache):
    """mlx-lm's ArraysCache with its slots given as inputs and read back after the call; `lengths` (B,) int32 is
    mlx-lm's own right-padding input (the real rows of a prefill chunk), and None leaves every row unmasked. Masks and
    padding are mlx-lm's own code."""

    def __init__(self, slots, lengths=None):
        super().__init__(len(slots))
        self.cache, self.lengths = list(slots), lengths

    def advance(self, n):
        """Nothing: each call takes its own lengths, and mlx-lm's advance would decrement them in place, changing the
        caller's array. A layer advances its cache last, so the call computes the same either way."""
