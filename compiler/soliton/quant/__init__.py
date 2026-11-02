"""Weight encoders (08-weights.md): the data a weight takes in each target encoding, from its source data. A source
is a dense float32 array, or an MLX affine weight as (codes, scales, biases); `exact` keeps an affine weight as it is
stored (the projections compute it through the grouped-conv decomposition), `fp16` rounds every weight to fp16, an
affine one decoded to the dense matrix it stands for first."""
import numpy as np

ENCODINGS = ("fp16", "exact")


def affine_to_dense(codes, scales, biases, bits, group_size):
    """MLX affine (codes packed least significant bits first in uint32 words; w = code · scale + bias per group of
    `group_size` inputs) as the float32 (O, I) matrix it stands for."""
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    q = (np.asarray(codes, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    q = q.reshape(*codes.shape[:-1], codes.shape[-1] * per_word).astype(np.float32)
    return (q * np.repeat(np.asarray(scales, np.float32), group_size, -1)
            + np.repeat(np.asarray(biases, np.float32), group_size, -1))


def to_fp16(x):
    """x rounded to fp16 (to nearest, ties to even), held in float32."""
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def encode(data, source_format, target):
    """A weight's data in `target` (None keeps the source)."""
    affine = source_format.get("kind") == "affine"
    if target is None or (target == "exact" and affine):
        return data
    if target in ("fp16", "exact"):
        dense = affine_to_dense(*data, source_format["bits"], source_format["group_size"]) if affine else data
        return to_fp16(dense)
    raise ValueError(f"no encoder for {target} (Soliton has {', '.join(ENCODINGS)})")
