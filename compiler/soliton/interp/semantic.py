"""Reference implementations of the semantic tier (`soliton.*`): the ops raising produces, with the meaning of the
mlx-lm code they stand for (qwen3_5: gated attention, Gated DeltaNet, the MLP and norms). States are values: a
function reads a state as an argument and returns its next value as a result; `kv_write` is the positional write
and `kv_read`, `state_write` mark the cache read and the state's next value for the state pass."""
import numpy as np

from .reference import (
    as_type,
    attend,
    cast,
    dequantize_affine,
    reference,
    rms_norm,
    rotate,
    sigmoid,
    silu,
    softplus,
    weight_matrix,
)


def _project(x, w, attrs):
    return np.matmul(x, weight_matrix(w, attrs).T)


reference("soliton.residual_add")(lambda args, attrs: [np.add(args[0], args[1])])
reference("soliton.cast")(as_type)
reference("soliton.rms_norm")(rms_norm)
reference("soliton.kv_read", "soliton.state_write")(lambda args, attrs: [args[0]])


@reference("soliton.linear", "soliton.lm_head")
def linear(args, attrs):
    y = _project(args[0], args[1], attrs)
    return [y + args[2] if len(args) > 2 else y]


@reference("soliton.glu_mlp")
def glu_mlp(args, attrs):
    x, gate, up, down = args
    return [_project(silu(_project(x, gate, attrs)) * _project(x, up, attrs), down, attrs)]


@reference("soliton.gelu_approx")
def gelu_approx(args, attrs):
    x = np.asarray(args[0], np.float32)
    return [0.5 * x * (1 + np.tanh(np.float32(attrs["scale"]) * (x + np.float32(attrs["cubic"]) * x ** 3)))]


@reference("soliton.embedding")
def embedding(args, attrs):
    """Rows of the table for integer ids of any shape; an affine table dequantizes only the rows it returns."""
    table, ids = args
    ids = np.asarray(ids, np.intp)
    if isinstance(table, tuple):
        rows = dequantize_affine(*(t[ids] for t in table), attrs["bits"], attrs["group_size"])
        return [cast(rows, attrs.get("dtype"))]
    return [cast(np.asarray(table, np.float32)[ids], attrs.get("dtype"))]


@reference("soliton.l2_norm")
def l2_norm(args, attrs):
    x = args[0]
    return [x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + attrs["eps"]) * attrs.get("scale", 1.0)]


@reference("soliton.gated_rms_norm")
def gated_rms_norm(args, attrs):
    x, z, w = args
    return [cast(rms_norm([x, w], attrs)[0] * silu(z), attrs.get("dtype"))]


@reference("soliton.rope")
def rope(args, attrs):
    """x (…, L, D) rotated at positions offset, offset + 1, …; attrs as mlx.RoPE (`dims` may be a part of D)."""
    x, offset = args
    positions = int(np.asarray(offset).reshape(-1)[0]) + np.arange(x.shape[-2])
    return [rotate(x, positions, attrs["dims"], attrs.get("base"), attrs.get("scale", 1.0),
                   attrs.get("traditional", False), inverse=attrs.get("inverse_frequencies"))]


@reference("soliton.rotate")
def rotate_by_tables(args, attrs):
    """RoPE from host tables cos, sin (1, 1, dims, S): x·cos + rotate_half(x)·sin on the first dims features."""
    x, cos, sin = args
    dims, half = attrs["dims"], attrs["dims"] // 2
    c, s = np.swapaxes(np.asarray(cos), -1, -2), np.swapaxes(np.asarray(sin), -1, -2)        # (1, 1, S, dims)
    x1, x2, rest = x[..., :half], x[..., half:dims], x[..., dims:]
    out = np.concatenate([x1 * c[..., :half] - x2 * s[..., :half], x2 * c[..., half:] + x1 * s[..., half:]], -1)
    return [np.concatenate([out, rest], -1)]


@reference("soliton.attention")
def attention(args, attrs):
    """softmax(q kᵀ · scale + mask) v (GQA), times sigmoid(gate) with an output gate; mask kind "none", "causal" or
    "array" (then an operand, boolean or additive)."""
    q, k, v, *rest = args
    kind = attrs.get("mask", "none")
    mask = rest.pop(0) if kind == "array" else None
    out = attend(q, k, v, attrs["scale"], mask, causal=kind == "causal")
    if attrs.get("output_gate"):
        out = out * sigmoid(rest[0])
    return [out]


@reference("soliton.mean_rows")
def mean_rows(args, attrs):
    b, s, c = args[0].shape
    return [np.mean(np.reshape(args[0], (b, s // attrs["rows"], attrs["rows"], c)), axis=2)]


@reference("soliton.causal_conv1d")
def causal_conv1d(args, attrs):
    """mlx-lm's DeltaNet conv: a depthwise causal conv over [window ; x], then the activation; the next window is the
    last K - 1 inputs, or with lengths the K - 1 inputs ending at each row's real length, or the rows the host's
    one-hot selection picks."""
    x, window, w, *lengths = args
    taps = w.shape[1]
    rows = np.concatenate([window, x], axis=1)                                 # (B, K - 1 + S, C)
    s = x.shape[1]
    y = sum(rows[:, j:j + s] * np.asarray(w, np.float32)[:, j, 0] for j in range(taps))
    y = silu(y) if attrs.get("activation") == "silu" else y
    if lengths and np.issubdtype(np.asarray(lengths[0]).dtype, np.floating):
        nxt = np.swapaxes(np.asarray(lengths[0], np.float32)[0, 0], 0, 1) @ rows[0]           # the host's selection
        nxt = nxt[None]
    elif lengths:
        ends = np.clip(np.asarray(lengths[0], np.intp), 0, s)
        nxt = np.stack([rows[b, e:e + taps - 1] for b, e in enumerate(ends)])
    else:
        nxt = rows[:, rows.shape[1] - (taps - 1):]
    return [y, nxt]


@reference("soliton.gated_delta")
def gated_delta(args, attrs):
    """mlx-lm's gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mask) on its ops path: β = sigmoid(b),
    g = exp(−exp(A_log) · softplus(a + dt_bias)); key heads repeat to the value heads; per step the state decays by g,
    takes the delta rule's update and is read by q. A masked step keeps the previous state."""
    q, k, v, a, b, a_log, dt_bias, state, *mask = args
    beta, g = sigmoid(b), np.exp(-np.exp(a_log) * softplus(a + dt_bias))
    rep = v.shape[2] // q.shape[2]
    q, k = np.repeat(q, rep, axis=2), np.repeat(k, rep, axis=2)
    ys = []
    for t in range(q.shape[1]):
        old = state
        state = state * g[:, t, :, None, None]
        kt = k[:, t, :, None, :]
        delta = (v[:, t] - (state * kt).sum(-1)) * beta[:, t, :, None]
        state = state + kt * delta[..., None]
        ys.append((state * q[:, t, :, None, :]).sum(-1))
        if mask:
            state = np.where(np.asarray(mask[0], bool)[:, t, None, None, None], state, old)
    return [np.stack(ys, axis=1), state]


@reference("soliton.kv_write")
def kv_write(args, attrs):
    """The cache with the new rows written at the offset along attrs axis (2: (B, heads, T, head_dim))."""
    cache, new, offset = args
    axis = attrs.get("axis", 2) % cache.ndim
    start = int(np.asarray(offset).reshape(-1)[0])
    out = np.array(cache)
    index = [slice(None)] * cache.ndim
    index[axis] = slice(start, start + new.shape[axis])
    out[tuple(index)] = new
    return [out]
