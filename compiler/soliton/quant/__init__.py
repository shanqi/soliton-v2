"""Weight encoders (08-weights.md): the data a weight takes in each target encoding, from its source data. A source
is a dense float32 array, or an MLX affine weight as (codes, scales, biases); `exact` keeps an affine weight as it is
stored (the projections compute it through the grouped-conv decomposition), `fp16` rounds every weight to fp16, an
affine one decoded to the dense matrix it stands for first, and `lut4-gN` palettizes a projection's (O, I) matrix,
decoded likewise, with a 16-entry table per N output channels (palettize())."""
import re

import numpy as np

ENCODINGS = ("fp16", "exact", "lut4-g8", "lut4-g16", "lut4-g32")
AFFINE_BITS = (4, 8)              # the bit widths whose codes pack whole into uint32 words that Soliton reads
LUT = re.compile(r"lut(\d)-g(\d+)")
FP16_MIN_NORMAL = 2.0 ** -14      # the Neural Engine flushes fp16 values below it to zero
BINS = 8192                       # histogram bins per table in palettize()'s k-means
IMPORTANCE_CAP = 1000.0           # a channel's importance is at most this times the median channel's (EXP-0040)
ITERATIONS = 1000                 # Lloyd steps at most; each costs little beside the histogram


def affine_to_dense(codes, scales, biases, bits, group_size):
    """MLX affine (codes packed least significant bits first in uint32 words; w = code · scale + bias per group of
    `group_size` inputs) as the float32 (O, I) matrix it stands for; ValueError for other bit widths."""
    if bits not in AFFINE_BITS:
        raise ValueError(f"{bits}-bit MLX affine codes: Soliton decodes {' and '.join(map(str, AFFINE_BITS))} bits")
    per_word = 32 // bits
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    q = (np.asarray(codes, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    q = q.reshape(*codes.shape[:-1], codes.shape[-1] * per_word).astype(np.float32)
    return (q * np.repeat(np.asarray(scales, np.float32), group_size, -1)
            + np.repeat(np.asarray(biases, np.float32), group_size, -1))


def to_fp16(x):
    """x rounded to fp16 (to nearest, ties to even), held in float32."""
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def lut_format(target):
    """(bits, output channels per table) of a palettized encoding such as `lut4-g32`; None for any other."""
    m = LUT.fullmatch(target or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def palettize(w, rows, importance=None, bits=4, chunk=1 << 23):
    """A (O, I) matrix as one table of 2^bits entries per `rows` output channels: (indices (O, I) uint8, tables
    (O / rows, 2^bits) float32 holding fp16 values in ascending order, those below fp16's smallest normal zero).

    Each table is a weighted 1-D k-means of its rows' values, each value weighing its input channel's mean square over
    calibration inputs (`importance`; 1 without them), the diagonal part of the output error E‖(Ŵ − W)x‖². A channel
    weighs at most IMPORTANCE_CAP times the median channel: a massive, nearly constant channel (one held 92% of the
    summed mean squares into an attention layer) would otherwise take the tables from the rest, and on held-out inputs
    the capped weighting moved the 27B's sample projections least (EXP-0040). The k-means runs on a histogram of each
    table's values (BINS bins, each holding its values' total weight and weighted sum, so a centroid is the exact mean
    of the bins it owns), from weighted quantiles, for at most ITERATIONS Lloyd steps. The centroids are then rounded
    to fp16, those below its smallest normal set to zero as the Neural Engine flushes them, and every value takes its
    nearest entry, the best choice under any per-value weight. Deterministic. ValueError when `rows` does not divide O
    or the importance is not I finite, non-negative values."""
    w = np.asarray(w, np.float32)
    o, n_in = w.shape
    if rows < 1 or o % rows:
        raise ValueError(f"{o} output channels do not split into tables of {rows}")
    if importance is None:
        h = np.ones(n_in)
    else:
        h = np.asarray(importance, np.float64)
        if h.shape != (n_in,) or not np.isfinite(h).all() or (h < 0).any() or not h.any():
            raise ValueError(f"importance must be {n_in} finite, non-negative values, not all zero")
        if np.median(h) > 0:
            h = np.minimum(h, IMPORTANCE_CAP * np.median(h))
        h = np.maximum(h, h.max() * 1e-12)          # every value keeps some weight
    groups, per = o // rows, rows * n_in
    indices = np.empty((o, n_in), np.uint8)
    tables = np.empty((groups, 2 ** bits), np.float32)
    weights = np.tile(h, rows)                       # a table's values in row-major order, each its channel's weight
    step = max(1, chunk // per)
    for g0 in range(0, groups, step):
        g1 = min(groups, g0 + step)
        v = w[g0 * rows:g1 * rows].reshape(g1 - g0, per).astype(np.float64)
        tables[g0:g1] = _tables(v, weights, 2 ** bits)
        mid = (tables[g0:g1, 1:] + tables[g0:g1, :-1]) / 2
        for j in range(g1 - g0):
            indices[(g0 + j) * rows:(g0 + j + 1) * rows] = np.searchsorted(mid[j], v[j]).reshape(rows, n_in)
    return indices, tables


class _Rows:
    """np.searchsorted within each row of a (G, n) array whose rows are sorted, each row's values in [lo, lo + span]:
    the rows normalized to [0, 1] and offset by 2 per row make one sorted array."""

    def __init__(self, a, lo, span):
        self.lo, self.span, self.n = lo[:, None], span[:, None], a.shape[1]
        self.offset = np.arange(a.shape[0])[:, None]
        self.flat = ((a - self.lo) / self.span + 2.0 * self.offset).ravel()

    def find(self, q):
        """For each row g, the positions of q[g] (each within the row's range) in row g."""
        at = np.searchsorted(self.flat, ((q - self.lo) / self.span + 2.0 * self.offset).ravel())
        return at.reshape(q.shape) - self.offset * self.n


def _tables(v, weights, k):
    """palettize()'s fp16 tables (G, k) for G tables' values v (G, n), the values weighted by `weights` (n,)."""
    G = v.shape[0]
    lo, hi = v.min(1), v.max(1)
    span = np.where(hi > lo, hi - lo, 1.0)
    b = np.minimum(((v - lo[:, None]) / span[:, None] * BINS).astype(np.int64), BINS - 1)
    flat = (b + np.arange(G)[:, None] * BINS).ravel()
    hw = np.bincount(flat, np.broadcast_to(weights, v.shape).ravel(), G * BINS).reshape(G, BINS)
    hx = np.bincount(flat, (v * weights).ravel(), G * BINS).reshape(G, BINS)
    centers = lo[:, None] + (np.arange(BINS) + 0.5) * span[:, None] / BINS
    means = np.clip(np.maximum.accumulate(np.where(hw > 0, hx / np.where(hw > 0, hw, 1), centers), axis=1),
                    lo[:, None], hi[:, None])  # each bin's mean (its center when empty), non-decreasing along a row
    cw = np.concatenate([np.zeros((G, 1)), np.cumsum(hw, 1)], 1)
    cx = np.concatenate([np.zeros((G, 1)), np.cumsum(hx, 1)], 1)
    total = cw[:, -1]
    quantile = _Rows(cw[:, 1:], np.zeros(G), total).find(total[:, None] * (np.arange(k) + 0.5) / k)
    c = np.take_along_axis(means, np.minimum(quantile, BINS - 1), 1)
    bins = _Rows(means, lo, span)
    for _ in range(ITERATIONS):
        cut = bins.find((c[:, 1:] + c[:, :-1]) / 2)   # bins [cut[j-1], cut[j]) are nearest centroid j
        edges = np.concatenate([np.zeros((G, 1), np.int64), cut, np.full((G, 1), BINS)], 1)
        sw = np.take_along_axis(cw, edges[:, 1:], 1) - np.take_along_axis(cw, edges[:, :-1], 1)
        sx = np.take_along_axis(cx, edges[:, 1:], 1) - np.take_along_axis(cx, edges[:, :-1], 1)
        new = np.sort(np.where(sw > 0, sx / np.where(sw > 0, sw, 1), c), 1)
        if np.array_equal(new, c):
            break
        c = new
    c = to_fp16(c)
    c[np.abs(c) < FP16_MIN_NORMAL] = 0.0
    return c


def encode(data, source_format, target, importance=None):
    """A weight's data in `target` (None keeps the source); for `lut4-gN`, palettize()'s (indices, tables), weighted
    by `importance` (its input channels' mean squares) when given."""
    affine = source_format.get("kind") == "affine"
    if target is None or (target == "exact" and affine):
        return data
    dense = affine_to_dense(*data, source_format["bits"], source_format["group_size"]) if affine else data
    if target in ("fp16", "exact"):
        return to_fp16(dense)
    if target in ENCODINGS and (lut := lut_format(target)):
        return palettize(dense, lut[1], importance, lut[0])
    raise ValueError(f"no encoder for {target} (Soliton has {', '.join(ENCODINGS)})")
