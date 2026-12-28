"""Reference implementations of the lowest tier: Neural Engine ops (`ne.*`, BC1S values (B, C, 1, S), each emitted
as MIL) and the host ops of the step program (`host.*`, the runtime's host-op vocabulary, 09-partitioning.md). A
compressed constant arrives decoded, as the dense array it stands for. Layouts follow the M0 graphs: masks
(1, keys, 1, S) at -40000, RoPE tables (1, 1, dims, S), one-hot KV writes (1, 1, S, T) (EXP-0017)."""
import numpy as np

from soliton.ir.typerules import MASKED

from .reference import attend, cast, reference, rope_angles, sigmoid, silu, softmax
from .semantic import embedding


def _out(x, attrs, default="fp16"):
    """A host op's output in its dtype attr (fp16 by default), under the interpreter's dtype policy."""
    return cast(x, attrs.get("dtype", default))


def _int(x):
    return int(np.asarray(x).reshape(-1)[0])


# ---------------------------------------------------------------------------------------------- ne.*
for kind, fn in {"add": np.add, "sub": np.subtract, "mul": np.multiply, "real_div": np.divide, "maximum": np.maximum,
                 "minimum": np.minimum}.items():
    reference(f"ne.{kind}")(lambda args, attrs, fn=fn: [fn(args[0], args[1])])
for kind, fn in {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "rsqrt": lambda x: 1 / np.sqrt(x), "sigmoid": sigmoid,
                 "silu": silu, "tanh": np.tanh}.items():
    reference(f"ne.{kind}")(lambda args, attrs, fn=fn: [fn(args[0])])
reference("ne.overwrite_state")(lambda args, attrs: [args[0]])


@reference("ne.conv1x1", "ne.grouped_conv1x1")
def conv1x1(args, attrs):
    """A 1x1 conv over BC1S x (B, Cin, 1, S) with kernel (Cout, Cin / groups, 1, 1): groups split the input channels
    and the output channels alike, as MIL's conv does."""
    x, w = args[0], np.asarray(args[1], np.float32)
    g = attrs.get("groups", 1)
    b, cin, h, s = x.shape
    y = np.einsum("goi,bgihs->bgohs", w[:, :, 0, 0].reshape(g, w.shape[0] // g, cin // g),
                  x.reshape(b, g, cin // g, h, s)).reshape(b, w.shape[0], h, s)
    return [y + np.asarray(args[2]).reshape(1, -1, 1, 1) if len(args) > 2 else y]


@reference("ne.einsum")
def einsum(args, attrs):
    return [np.einsum(attrs["equation"], *args)]


@reference("ne.softmax")
def ne_softmax(args, attrs):
    return [softmax(args[0], attrs["axis"])]


@reference("ne.attention")
def ne_attention(args, attrs):
    q, k, v = (np.swapaxes(x, 2, 3) for x in args[:3])
    return [np.swapaxes(attend(q, k, v, attrs["scale"], args[3] if len(args) > 3 else None), 2, 3)]


for kind, fn in {"reduce_sum": np.sum, "reduce_mean": np.mean, "reduce_max": np.max}.items():
    reference(f"ne.{kind}")(lambda args, attrs, fn=fn: [fn(args[0], axis=tuple(attrs["axes"]),
                                                            keepdims=attrs.get("keep_dims", True))])


@reference("ne.reshape")
def ne_reshape(args, attrs):
    return [np.reshape(args[0], attrs["shape"])]


@reference("ne.transpose")
def ne_transpose(args, attrs):
    return [np.transpose(args[0], attrs["perm"])]


@reference("ne.concat")
def ne_concat(args, attrs):
    return [np.concatenate(args, axis=attrs["axis"])]


@reference("ne.slice")
def ne_slice(args, attrs):
    strides = attrs.get("stride", [1] * args[0].ndim)
    return [args[0][tuple(slice(a, b, s) for a, b, s in zip(attrs["begin"], attrs["end"], strides, strict=True))]]


@reference("ne.matmul")
def ne_matmul(args, attrs):
    a = np.swapaxes(args[0], -1, -2) if attrs.get("transpose_x") else args[0]
    b = np.swapaxes(args[1], -1, -2) if attrs.get("transpose_y") else args[1]
    return [np.matmul(a, b)]


@reference("ne.blend_state")
def blend_state(args, attrs):
    """The `state_blend` KV write: cache (B, C, 1, T) keeps the columns no row writes and takes new (B, C, 1, S)
    where the one-hot matrix (1, 1, S, T) places it."""
    cache, new, onehot = args
    w = onehot[0, 0]
    written = np.einsum("bcs,st->bct", new[:, :, 0], w)[:, :, None]
    return [cache * (1 - w.sum(axis=0)) + written]


# ---------------------------------------------------------------------------------------------- host.*
@reference("host.embedding_lookup")
def embedding_lookup(args, attrs):
    """The rows of ids (S,), or their `columns` [begin, end), as a BC1S input (1, D, 1, S), each value times `scale`
    in float32. A token of `placeholders` that `reads` another has that one's row; the others' rows are the caller's,
    the optional third argument (n, D), in order, as they are; without it they have their own."""
    table, ids, *given = args
    ids, stands = np.asarray(ids).reshape(-1), {p["token"]: p.get("reads") for p in attrs.get("placeholders", [])}
    read = np.array([i if stands.get(i) is None else stands[i] for i in ids.tolist()], ids.dtype)
    rows = embedding([table, read], {**attrs, "dtype": None})[0]
    if attrs.get("columns") is not None:
        rows = rows[:, slice(*attrs["columns"])]
    if attrs.get("scale", 1.0) != 1.0:
        rows = rows * np.float32(attrs["scale"])
    if given:
        at = [j for j, i in enumerate(ids.tolist()) if i in stands and stands[i] is None][:len(given[0])]
        rows = np.array(rows, np.float32)
        rows[at] = given[0]
    return [_out(rows.T[None, :, None, :], attrs)]


@reference("host.rope_tables")
def rope_tables(args, attrs):
    """cos and sin (1, 1, dims, S) at positions (S,), or at offset + 0 … chunk − 1, each half repeated for the
    rotate-half form, from float64."""
    positions = _int(args[0]) + np.arange(attrs["chunk"]) if "chunk" in attrs else np.asarray(args[0])
    theta = rope_angles(positions, attrs["dims"], attrs.get("base"), attrs.get("scale", 1.0),
                        attrs.get("inverse_frequencies"))
    theta = np.concatenate([theta, theta], axis=-1).T[None, None]
    return [_out(np.cos(theta), attrs), _out(np.sin(theta), attrs)]


@reference("host.make_mask")
def make_mask(args, attrs):
    """Query i (position offset + i) may read cache columns before the offset and new rows up to i that are real
    (below the length): `readonly_io` keys are [T cache columns ; S new rows], `state_blend` keys the T columns
    after the write. With a `window` W the cache columns are host.kv_window's: positions offset − W …, and query i also
    reads no position W or more before its own; or, after the write (`state_blend`, one row), those that end at the
    offset."""
    offset, t, s = _int(args[0]), attrs["capacity"], attrs["chunk"]
    length = _int(args[1]) if len(args) > 1 else s
    i = np.arange(s)[None]
    if attrs["pattern"] == "readonly_io":
        j = np.arange(t + s)[:, None]
        keep = np.where(j < t, j < offset, (j - t <= i) & (j - t < length))
        if attrs.get("window") is not None:
            keep = np.where(j < t, j >= t - offset, keep) & (j > i)          # key j is position offset - W + j
    else:
        j = np.arange(t)[:, None]
        keep = (j < offset + i + 1) & (j < offset + length) if attrs.get("window") is None else j >= t - 1 - offset
    return [_out(np.where(keep, 0.0, MASKED)[None, :, None, :], attrs)]


@reference("host.kv_window")
def kv_window(args, attrs):
    """The cache columns of positions offset − W … offset − 1, for `window` W, or with the pattern `state_blend` of
    offset − W + 1 … offset; zeros before position 0. Of several caches, one's channels after another's."""
    cache, w = np.concatenate([np.asarray(a) for a in args[:-1]], 1), attrs["window"]
    end = _int(args[-1]) + (attrs.get("pattern") == "state_blend")
    rows = cache[..., max(0, end - w):end]
    return [np.concatenate([np.zeros((*cache.shape[:3], w - rows.shape[3]), cache.dtype), rows], -1)]


@reference("host.kv_onehot")
def kv_onehot(args, attrs):
    """Row s of the chunk writes cache column offset + s; padded rows (from the length on) write nothing."""
    offset, t, s = _int(args[0]), attrs["capacity"], attrs["chunk"]
    n = _int(args[1]) if len(args) > 1 else s
    out = np.zeros((s, t), np.float32)
    out[np.arange(n), offset + np.arange(n)] = 1
    return [_out(out[None, None], attrs)]


@reference("host.row_mask")
def row_mask(args, attrs):
    """1 for the real rows of a chunk (below the length), 0 for its right padding: (1, 1, 1, S)."""
    keep = np.arange(attrs["chunk"]) < _int(args[0])
    return [_out(keep.reshape(1, 1, 1, -1), attrs)]


@reference("host.conv_select")
def conv_select(args, attrs):
    """The one-hot (1, 1, K - 1 + S, taps) that picks the next conv window from [old window ; chunk rows]: the taps
    rows ending at the real length, as mlx-lm's lengths-based conv-state write (taps K - 1, the default) or as the
    4-tap window (taps K, whose first row is none when no row is real)."""
    w, s = attrs["window"], attrs["chunk"]
    taps = attrs.get("taps", w)
    end = min(max(_int(args[0]), 0), s)
    rows = end + w - taps + np.arange(taps)
    out = np.zeros((w + s, taps), np.float32)
    out[rows[rows >= 0], np.arange(taps)[rows >= 0]] = 1
    return [_out(out[None, None], attrs)]


@reference("host.kv_store")
def kv_store(args, attrs):
    """The `readonly_io` host write: new columns (1, C, 1, S) into the cache (1, C, 1, T) from the offset, skipping
    padded columns past the length; or into `caches` caches, each one's channels of the columns after another's."""
    count = attrs.get("caches", 1)
    out, new, offset = [np.array(a) for a in args[:count]], args[count], _int(args[count + 1])
    n, at = _int(args[count + 2]) if len(args) > count + 2 else new.shape[3], 0
    for cache in out:
        cache[..., offset:offset + n] = new[:, at:at + cache.shape[1], :, :n]
        at += cache.shape[1]
    return out


@reference("host.logits_merge")
def logits_merge(args, attrs):
    """Shards' logits (1, V_j, 1, S) to (S, V)."""
    return [_out(np.concatenate([np.asarray(a)[0, :, 0, :].T for a in args], axis=-1), attrs, "fp32")]


@reference("host.cluster_sample")
def cluster_sample(args, attrs):
    """Greedy sampling over the tokens of the `top` best clusters: the scores of the clusters (1, C, 1, 1), the row the
    tokens are scored by (1, D, 1, 1), the table's rows (V, D) and the token ids (V,), one cluster's after another's.
    Of equal scores the token of the better cluster wins, then the earlier in its cluster; of equal clusters the first
    in order."""
    clusters, row = (np.asarray(a, np.float32).reshape(-1) for a in args[:2])
    table, ordering = np.asarray(args[2], np.float32), np.asarray(args[3])
    best = np.argsort(-clusters, kind="stable")[:attrs["top"]]
    tokens = ordering.reshape(len(clusters), -1)[best].reshape(-1)
    return [tokens[np.argmax(table[tokens] @ row)].reshape(1).astype(np.int32)]


@reference("host.sample")
def sample(args, attrs):
    """Greedy sampling; the runtime's other samplers draw random numbers and have no reference here."""
    if attrs.get("method", "greedy") != "greedy":
        raise NotImplementedError(f"host.sample has a reference for greedy sampling only, not {attrs['method']}")
    return [np.argmax(args[0], axis=-1).astype(np.int32)]
