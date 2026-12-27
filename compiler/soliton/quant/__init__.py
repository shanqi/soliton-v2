"""Weight encoders (08-weights.md): the data a weight takes in each target encoding, from its source data. A source
is a dense float32 array, or an MLX affine weight as (codes, scales, biases); `exact` keeps an affine weight as it is
stored (the projections compute it through the grouped-conv decomposition), `fp16` rounds every weight to fp16, an
affine one decoded to the dense matrix it stands for first, `lut4-gN` palettizes a projection's (O, I) matrix,
decoded likewise, with a 16-entry table per N output channels (palettize()), `lut4-gN-pc` also scales each of its rows
(palettize_scaled()), `lut2-gN-pc` likewise with tables of 4 entries, and `int8-pc` scales each of its rows
into symmetric int8 codes (scale_rows()). The encodings with a scale per row keep an affine weight's own codes where it
is stored that way (per_channel())."""
import re

import numpy as np

ENCODINGS = ("fp16", "exact", "lut4-g8", "lut4-g16", "lut4-g32", "lut4-g16-pc", "lut2-g16-pc", "int8-pc")
AFFINE_BITS = (2, 4, 8)              # the bit widths whose codes pack whole into uint32 words that Soliton reads
LUT = re.compile(r"lut(\d)-g(\d+)(-pc)?")
ROUNDS = 3                        # palettize_scaled()'s rounds of fitting its tables, then its rows' scales
FP16_MIN_NORMAL = 2.0 ** -14      # the Neural Engine flushes fp16 values below it to zero
INT8_LEVELS = 127                 # int8-pc's codes are symmetric, −127 … 127
BINS = 65536                      # histogram bins per table in palettize()'s k-means; a smaller table is exact
IMPORTANCE_CAP = 1000.0           # a channel's importance is at most this times the median channel's (EXP-0040)
ITERATIONS = 1000                 # Lloyd steps at most; each costs little beside the histogram


def affine_to_dense(codes, scales, biases, bits, group_size):
    """MLX affine (codes packed least significant bits first in uint32 words; w = code · scale + bias per group of
    `group_size` inputs) as the float32 (O, I) matrix it stands for; ValueError for other bit widths."""
    if bits not in AFFINE_BITS:
        raise ValueError(f"{bits}-bit MLX affine codes: Soliton decodes {', '.join(map(str, AFFINE_BITS))} bits")
    per_word = 32 // bits
    codes = np.asarray(codes, np.uint32)
    width = codes.shape[-1] * per_word
    groups = (*codes.shape[:-1], width // group_size)
    if width % group_size or np.shape(scales) != groups or np.shape(biases) != groups:
        raise ValueError(f"codes {list(codes.shape)} at {bits} bits in groups of {group_size} take scales and biases "
                         f"{list(groups)}, not {list(np.shape(scales))} and {list(np.shape(biases))}")
    q = np.empty((*codes.shape, per_word), np.uint8)        # unpacked a field at a time, a byte each: a head of
    for j in range(per_word):                               # 248,320 rows would take gigabytes more at once
        q[..., j] = (codes >> np.uint32(j * bits)) & np.uint32((1 << bits) - 1)
    w = q.reshape(*codes.shape[:-1], width // group_size, group_size).astype(np.float32)
    w *= np.asarray(scales, np.float32)[..., None]          # each group by its scale and bias, in place
    w += np.asarray(biases, np.float32)[..., None]
    return w.reshape(*codes.shape[:-1], width)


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
    the capped weighting moved the 27B's sample projections least (EXP-0040). The k-means runs on each table's values
    sorted, or, for a table of more than BINS values, on a histogram of them (BINS bins, each holding its values' total
    weight and weighted sum, so a centroid is the exact mean of the bins it owns): Lloyd's steps to a fixed point (at
    most ITERATIONS) from the weighted quantiles and from a greedy weighted D² seeding, the cheaper kept per table. On
    the 27B's weights its tables cost 4–32% less than Lloyd's on the values themselves from the quantiles alone, and
    it keeps a lone value far from the rest (EXP-0040). The centroids are then rounded to fp16, those below its
    smallest normal set to zero as the Neural Engine flushes them, and every value takes its nearest entry, the best
    choice under any per-value weight. Deterministic, each table alike wherever it falls in a chunk. ValueError when
    `rows` does not divide O or the importance is not I finite, non-negative values."""
    w = np.asarray(w, np.float32)
    o, n_in = w.shape
    if rows < 1 or o % rows:
        raise ValueError(f"{o} output channels do not split into tables of {rows}")
    if importance is None:
        h = np.ones(n_in)
    else:
        h = _importance(importance, n_in)
    groups, per = o // rows, rows * n_in
    indices = np.empty((o, n_in), np.uint8)
    tables = np.empty((groups, 2 ** bits), np.float32)
    weights = np.tile(h, rows)                       # a table's values in row-major order, each its channel's weight
    step = max(1, chunk // (max(per, 4 * BINS) if per > BINS else 4 * per))   # a chunk's values, histograms, fit
    for g0 in range(0, groups, step):
        g1 = min(groups, g0 + step)
        v = w[g0 * rows:g1 * rows].reshape(g1 - g0, per).astype(np.float64)
        tables[g0:g1] = _tables(v, weights, 2 ** bits)
        mid = (tables[g0:g1, 1:] + tables[g0:g1, :-1]) / 2
        for j in range(g1 - g0):
            indices[(g0 + j) * rows:(g0 + j + 1) * rows] = np.searchsorted(mid[j], v[j]).reshape(rows, n_in)
    return indices, tables


def _importance(importance, n_in):
    """Each input channel's weight, from its importance, as palettize() describes; ValueError for one it cannot take."""
    h = np.asarray(importance, np.float64)
    if h.shape != (n_in,) or not np.isfinite(h).all() or (h < 0).any() or not h.any():
        raise ValueError(f"importance must be {n_in} finite, non-negative values, not all zero")
    if np.median(h) > 0:
        h = np.minimum(h, IMPORTANCE_CAP * np.median(h))
    return np.maximum(h, h.max() * 1e-12)          # every value keeps some weight


class _Rows:
    """np.searchsorted (side 'left') within each row of a (G, n) array whose rows are sorted: one binary search over
    every row at once, comparing the values themselves, so that no row's result depends on another's."""

    def __init__(self, a):
        self.a, self.n, self.rows = a, a.shape[1], np.arange(a.shape[0])[:, None]

    def find(self, q):
        """For each row g, the positions of q[g] in row g."""
        lo, hi = np.zeros(q.shape, np.int64), np.full(q.shape, self.n, np.int64)
        for _ in range(self.n.bit_length()):
            mid = (lo + hi) // 2
            below = self.a[self.rows, np.minimum(mid, self.n - 1)] < q
            moving = lo < hi
            lo, hi = np.where(moving & below, mid + 1, lo), np.where(moving & ~below, mid, hi)
        return lo


def _tables(v, weights, k):
    """palettize()'s fp16 tables (G, k) for G tables' values v (G, n), the values weighted by `weights` (n,) or (G, n):
    Lloyd on the values sorted (each its own bin), or on a histogram of BINS bins when n > BINS, from two starts,
    keeping per table the fixed point of lower cost."""
    G, n = v.shape
    if n <= BINS:
        order = np.argsort(v, axis=1, kind="stable")
        means = np.take_along_axis(v, order, 1)
        hw = np.take_along_axis(np.broadcast_to(np.asarray(weights, np.float64), v.shape), order, 1)
        hx = means * hw
    else:
        lo, hi = v.min(1), v.max(1)
        span = np.where(hi > lo, hi - lo, 1.0)
        n = BINS
        b = np.minimum(((v - lo[:, None]) / span[:, None] * n).astype(np.int64), n - 1)
        flat = (b + np.arange(G)[:, None] * n).ravel()
        hw = np.bincount(flat, np.broadcast_to(weights, v.shape).ravel(), G * n).reshape(G, n)
        hx = np.bincount(flat, (v * weights).ravel(), G * n).reshape(G, n)
        centers = lo[:, None] + (np.arange(n) + 0.5) * span[:, None] / n
        means = np.clip(np.maximum.accumulate(np.where(hw > 0, hx / np.where(hw > 0, hw, 1), centers), axis=1),
                        lo[:, None], hi[:, None])  # each bin's mean (its center when empty), non-decreasing
    sums = [np.concatenate([np.zeros((G, 1)), np.cumsum(a, 1)], 1)    # prefix sums of Σw, Σwx, Σwx² by bin
            for a in (hw, hx, np.where(hw > 0, hx ** 2 / np.where(hw > 0, hw, 1), 0))]
    total = sums[0][:, -1]
    quantile = _Rows(sums[0][:, 1:]).find(total[:, None] * (np.arange(k) + 0.5) / k)
    bins = _Rows(means)
    best = cost = None
    for start in (np.take_along_axis(means, np.minimum(quantile, n - 1), 1), _seeded(means, hw, k)):
        c, e = _lloyd(start, bins, sums)
        if best is None:
            best, cost = c, e
        else:
            best = np.where((e < cost)[:, None], c, best)
            cost = np.minimum(cost, e)
    c = to_fp16(best)
    c[np.abs(c) < FP16_MIN_NORMAL] = 0.0
    return c


def _seeded(means, hw, k):
    """k starting centroids (G, k) by greedy weighted D² seeding on the histogram: the weighted median bin, then each
    time the bin of largest weight times squared distance to the centroids so far, which reaches a lone value far from
    the rest (Lloyd from the quantiles alone moves toward one by less than a bin per step, and stops)."""
    rows = np.arange(means.shape[0])
    cw = np.cumsum(hw, 1)
    c = [means[rows, np.minimum((cw < cw[:, -1:] / 2).sum(1), means.shape[1] - 1)]]
    d2 = (means - c[0][:, None]) ** 2
    for _ in range(k - 1):
        c.append(means[rows, np.argmax(hw * d2, axis=1)])
        d2 = np.minimum(d2, (means - c[-1][:, None]) ** 2)
    return np.sort(np.stack(c, 1), 1)


def _lloyd(c, bins, sums):
    """Lloyd's steps on the histogram from centroids c (G, k) to a fixed point (at most ITERATIONS): (centroids, each
    table's cost Σ w·(x − c)² over its bins' means), from the prefix sums of Σw, Σwx and Σwx² by bin."""
    G = c.shape[0]
    cw, cx, cq = sums

    def between(prefix, edges):
        return np.take_along_axis(prefix, edges[:, 1:], 1) - np.take_along_axis(prefix, edges[:, :-1], 1)

    for step in range(ITERATIONS + 1):
        cut = bins.find((c[:, 1:] + c[:, :-1]) / 2)   # bins [cut[j-1], cut[j]) are nearest centroid j
        edges = np.concatenate([np.zeros((G, 1), np.int64), cut, np.full((G, 1), bins.n)], 1)
        sw, sx = between(cw, edges), between(cx, edges)
        new = np.sort(np.where(sw > 0, sx / np.where(sw > 0, sw, 1), c), 1)
        if step == ITERATIONS or np.array_equal(new, c):
            break
        c = new
    return c, (between(cq, edges) - 2 * c * sx + c ** 2 * sw).sum(1)


def scale_rows(w, chunk=1 << 22):
    """A (O, I) matrix as symmetric int8 codes scaled per row (`int8-pc`): (codes (O, I) int8 in [−127, 127], scales
    (O,) float32 holding fp16 values), row r standing for codes[r] · scales[r].

    A row's scale is max|w[r]| / 127 rounded to fp16, and never below fp16's smallest normal (2^-14), which the Neural
    Engine would flush to zero: a row of zeros, or of values all below 127 · 2^-14, takes 2^-14. Each code is the value
    over its row's fp16 scale, rounded to nearest (ties to even) and clipped to ±127, so a row's largest value keeps
    its code ±127 whichever way its scale rounded. Every code times its scale is then zero or a normal fp16 magnitude.
    Rows are encoded `chunk` values at a time, so an LM head takes little memory beyond its codes. ValueError for a
    matrix with no columns or a value that is not finite, or a row whose scale overflows fp16."""
    w = np.asarray(w, np.float32)
    if w.ndim != 2 or w.shape[1] == 0:
        raise ValueError(f"int8-pc scales the rows of a matrix with columns, not {list(w.shape)}")
    o, n_in = w.shape
    codes = np.empty((o, n_in), np.int8)
    scales = np.empty(o, np.float32)
    step = max(1, chunk // n_in)
    for r0 in range(0, o, step):
        block = w[r0:r0 + step]
        if not np.isfinite(block).all():
            raise ValueError(f"rows {r0}…{r0 + len(block) - 1} hold a value that is not finite")
        with np.errstate(over="ignore"):            # a scale beyond fp16's range is inf, refused below
            s = np.maximum(to_fp16(np.abs(block).max(1) / INT8_LEVELS), FP16_MIN_NORMAL)
        if not np.isfinite(s).all():
            raise ValueError(f"a row among {r0}…{r0 + len(block) - 1} needs a scale beyond fp16's largest value")
        scales[r0:r0 + step] = s
        codes[r0:r0 + step] = np.clip(np.rint(block / s[:, None]), -INT8_LEVELS, INT8_LEVELS)
    return codes, scales


def per_channel(codes, scales, biases, bits):
    """An MLX affine weight whose rows each have one scale and the symmetric bias −2^(bits − 1) · scale, as a checkpoint
    quantized per output channel is stored, as (signed codes (O, I) int8, scales (O,) float32); None for any other, and
    for scales fp16 does not hold as normal values. A row whose scale is zero is returned as zero codes."""
    s, b = np.asarray(scales, np.float32), np.asarray(biases, np.float32)
    row, dead = s[:, 0], s[:, 0] == 0
    if (s != s[:, :1]).any() or (b != -float(2 ** (bits - 1)) * s).any() or dead.all() or \
            (np.abs(row[~dead]) < FP16_MIN_NORMAL).any() or (to_fp16(row) != row).any():
        return None
    q = (np.asarray(codes, np.uint32)[..., None] >> (np.arange(32 // bits, dtype=np.uint32) * bits)) & \
        np.uint32((1 << bits) - 1)
    signed = (q.astype(np.int16) - 2 ** (bits - 1)).reshape(len(q), -1).astype(np.int8)
    return np.where(dead[:, None], np.int8(0), signed), np.where(dead, np.float32(FP16_MIN_NORMAL), row)


def palettize_scaled(w, rows, importance=None, bits=4, chunk=1 << 24):
    """A (O, I) matrix as palettize()'s tables with a scale per output channel: (indices, tables, scales (O,) float32
    holding fp16 values), row r standing for tables[r // rows][indices[r]] · scales[r].

    The rows of a table share its 16 values up to their scales, so a channel much smaller than its neighbours keeps its
    own resolution. A row starts at its root mean square; then, ROUNDS times, each table is fit to its rows over their
    scales, a value weighing its column's importance times its row's scale squared (its share of the output's error),
    and each row takes the least-squares scale for the entries its values are nearest. The largest scale of the matrix
    is kept in (½, 1], the tables taking the power of two, so that what a projection makes of the entries alone stays
    of the size of its output; the scale of a row of zeros is zero. ValueError as palettize()'s."""
    w = np.asarray(w, np.float32)
    o, n_in = w.shape
    if rows < 1 or o % rows:
        raise ValueError(f"{o} output channels do not split into tables of {rows}")
    h = np.ones(n_in) if importance is None else _importance(importance, n_in)
    indices, tables = np.empty((o, n_in), np.uint8), np.empty((o // rows, 2 ** bits), np.float32)
    rms = np.sqrt(np.einsum("ri,ri,i->r", w, w, h, dtype=np.float64) / h.sum())
    unit = 2.0 ** np.ceil(np.log2(rms.max())) if rms.max() > 0 else 1.0     # the largest scale is in (½, 1] of it
    scales = np.maximum(to_fp16(rms / unit), FP16_MIN_NORMAL)
    step = max(1, chunk // (rows * n_in))
    for g0 in range(0, o // rows, step):
        g1 = min(o // rows, g0 + step)
        lo, hi = g0 * rows, g1 * rows
        block = w[lo:hi].astype(np.float64)
        for turn in range(ROUNDS + 1):
            s = scales[lo:hi].astype(np.float64)[:, None]
            v = (block / s).reshape(g1 - g0, -1)
            t = _tables(v, (h * s ** 2).reshape(g1 - g0, -1), 2 ** bits)
            mid = _Rows((t[:, 1:] + t[:, :-1]) / 2)
            at = np.stack([np.searchsorted(m, x) for m, x in zip(mid.a, v, strict=True)])
            if turn == ROUNDS:
                break
            entry = np.take_along_axis(t.astype(np.float64), at, 1).reshape(hi - lo, n_in)
            square = (h * entry ** 2).sum(1)
            fit = np.where(square > 0, (h * entry * block).sum(1) / np.where(square > 0, square, 1), s[:, 0])
            scales[lo:hi] = np.where(fit >= FP16_MIN_NORMAL, to_fp16(fit), scales[lo:hi])
        tables[g0:g1], indices[lo:hi] = t, at.reshape(hi - lo, n_in)
    return indices, tables, np.where(rms == 0, np.float32(0), scales).astype(np.float32)


def _kept(codes, scales, rows, bits):
    """per_channel()'s codes and scales as palettize_scaled()'s (indices, tables, scales): every table the codes'
    values, times the power of two that keeps the largest scale in (½, 1]."""
    unit = 2.0 ** np.ceil(np.log2(np.abs(scales).max()))
    lo = 2 ** (bits - 1)
    table = to_fp16(np.arange(-lo, lo) * unit)
    indices = (codes.astype(np.int16) + lo).astype(np.uint8)
    return indices, np.tile(table, (len(codes) // rows, 1)), to_fp16(scales / unit)


def encode(data, source_format, target, importance=None):
    """A weight's data in `target` (None keeps the source); for `lut4-gN`, palettize()'s (indices, tables), weighted
    by `importance` (its input channels' mean squares) when given; for `lut<b>-gN-pc`, palettize_scaled()'s (indices,
    tables, scales), likewise; for `int8-pc`, scale_rows()'s (codes, scales). In the last two, an affine weight of as
    many bits that is stored with a scale per row keeps its codes."""
    affine = source_format.get("kind") == "affine"
    if target is None or (target == "exact" and affine):
        return data
    m = LUT.fullmatch(target)
    if affine and source_format["bits"] == (8 if target == "int8-pc" else int(m.group(1)) if m and m.group(3) else 0) \
            and (stored := per_channel(*data, source_format["bits"])) is not None:
        if target != "int8-pc":
            return _kept(*stored, int(m.group(2)), int(m.group(1)))
        if stored[0].min() >= -INT8_LEVELS:
            return stored
    dense = affine_to_dense(*data, source_format["bits"], source_format["group_size"]) if affine else data
    if target in ("fp16", "exact"):
        return to_fp16(dense)
    if target == "int8-pc":
        return scale_rows(dense)
    if target in ENCODINGS and (lut := lut_format(target)):
        return (palettize_scaled if m.group(3) else palettize)(dense, lut[1], importance, lut[0])
    raise ValueError(f"no encoder for {target} (Soliton has {', '.join(ENCODINGS)})")
