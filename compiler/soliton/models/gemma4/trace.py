"""The gemma4 trace plan (04-tracing.md): the text decoder's blocks, each traced through mlx-lm's own layer code and
mask helper against the KV shim; the head, as mlx-lm's text Model applies it; and the whole forward pass, mlx-lm's own
call from token rows to logits.

mlx-lm computes every block's per-layer input before the first block: one projection of the token embeddings to a row
for all blocks, normalized block by block and added to the token's per-layer embeddings. A block here computes its own
part, from the rows of that projection that make it (`…per_layer_model_projection.weight[lo:hi]`), so it takes the
token embeddings beside its hidden rows, and its own columns of the per-layer embeddings.

A block that shares a KV cache takes the state of the block that owns it, as it was before this call, and the rows
that block adds in this call (`kv_k_new`, `kv_v_new`): it reads what mlx-lm hands on, the cache after its update."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import gemma4_text

from soliton.trace.capture import parameters, with_parameters
from soliton.trace.plan import Block, Step
from soliton.trace.shims import StaticKV

PREFIX = "language_model."
PROJECTION = f"{PREFIX}model.per_layer_model_projection."
NORM = f"{PREFIX}model.per_layer_projection_norm."
ROLES = ("kv_k", "kv_v")


def kind_of(layer):
    a = layer.self_attn
    return ("sliding" if a.is_sliding else "full") + ("" if a.has_kv else "_shared")


def blocks(model):
    text = model.language_model
    return [Block(i, kind_of(layer), f"{PREFIX}model.layers.{i}.", text) for i, layer in enumerate(text.model.layers)]


def types(model):
    """mlx-lm's dtypes, from one stock decode step built lazily (nothing is evaluated): its hidden states and what its
    own caches hold."""
    text = model.language_model
    cache = text.make_cache()
    ids = mx.zeros((1, 1), mx.int32)
    text(ids, cache=cache)
    return {"hidden": text.model.embed_tokens(ids).dtype, "kv_k": cache[0].keys.dtype, "kv_v": cache[0].values.dtype}


def window(text, layer):
    """The sliding window a layer attends over; None for every position."""
    return text.model.window_size if layer.self_attn.is_sliding else None


def state_inputs(block, T, types):
    """The block's state inputs, [(role, state, example)]: its own KV cache, or the one it shares."""
    text = block.module
    source = text.model.previous_kvs[block.index]
    a = text.model.layers[source].self_attn
    return [(role, f"{role}[{source}]", mx.zeros((1, a.n_kv_heads, T, a.head_dim), types[role])) for role in ROLES]


def _rows(text, S, types, *roles):
    """The hidden rows, the token embeddings (`embeddings`), or both."""
    hidden = text.model.norm.weight.shape[0]
    return [(role, None, mx.zeros((1, S, hidden), types["hidden"])) for role in roles]


def layer_rows(projection, lo, hi):
    """The parameters of rows [lo, hi) of a projection, by path."""
    return {f"{PROJECTION}{name}[{lo}:{hi}]": a[lo:hi] for name, a in projection.parameters().items()}


def project(projection, x, rows):
    """mlx-lm's projection of x through some of its rows alone: `rows` as layer_rows gives them."""
    weights = {path.removeprefix(PROJECTION).split("[")[0]: a for path, a in rows.items()}
    if not isinstance(projection, nn.QuantizedLinear):
        return x @ weights["weight"].T
    return mx.quantized_matmul(x, weights["weight"], scales=weights["scales"], biases=weights["biases"],
                               transpose=True, group_size=projection.group_size, bits=projection.bits)


def layer_input(stack, embeddings, tokens, rows):
    """A block's part of mlx-lm's per-layer inputs (Gemma4TextModel._project_per_layer_inputs)."""
    h = project(stack.per_layer_model_projection, embeddings, rows) * stack.per_layer_projection_scale
    return (stack.per_layer_projection_norm(h) + tokens) * stack.per_layer_input_scale


def block_step(block, S, T, types, entry=None):
    text, i = block.module, block.index
    stack, layer = text.model, text.model.layers[i]
    states, span = state_inputs(block, T, types), window(text, layer)
    size = stack.hidden_size_per_layer_input
    rows = layer_rows(stack.per_layer_model_projection, i * size, (i + 1) * size)
    args = [*_rows(text, S, types, "hidden", "embeddings"),
            ("layer_embeddings", None, mx.zeros((1, S, size), types["hidden"])),
            ("position", None, mx.array(0, mx.int32)), ("mask", None, mx.zeros((1, 1, S, T), types["hidden"])), *states]
    shared = not layer.self_attn.has_kv
    if shared:
        args += [(f"{role}_new", None, mx.zeros((*a.shape[:2], S, a.shape[3]), a.dtype)) for role, _, a in states]

    def step(given, h, embeddings, tokens, offset, mask, keys, values, *new):
        x = layer_input(stack, embeddings, tokens, given)
        kv = StaticKV(keys, values, offset, mask, span)
        mask = gemma4_text.create_attention_mask(h, kv, window_size=span)
        if shared:
            h, _, _ = layer(h, mask, None, per_layer_input=x, shared_kv=kv.update_and_fetch(*new), offset=offset)
            return h
        h, _, _ = layer(h, mask, kv, per_layer_input=x)
        return h, kv.keys, kv.values

    def call(*inputs, **params):
        given = {path: params.pop(path) for path in rows}
        return with_parameters(text, PREFIX, lambda *a: step(given, *a))(*inputs, **params)
    results = [("hidden_out", None), *([] if shared else [(f"{role}_out", state) for role, state, _ in states])]
    return Step(call, args, results, {**parameters(layer, block.prefix),
                                      **parameters(stack.per_layer_projection_norm, NORM), **rows})


def head_step(model, S, types):
    """The tail of mlx-lm's text Model call: its final norm, the tied embedding as the LM head, and the soft cap of the
    logits."""
    text = model.language_model

    def step(h):
        logits = text.model.embed_tokens.as_linear(text.model.norm(h))
        cap = text.final_logit_softcapping
        return logits if cap is None else gemma4_text.logit_softcap(cap, logits)
    params = {k: v for name in ("norm", "embed_tokens")
              for k, v in parameters(getattr(text.model, name), f"{PREFIX}model.{name}.").items()}
    return Step(with_parameters(text, PREFIX, step), _rows(text, S, types, "hidden"), [("logits", None)], params)


def stack_step(model, S, T, types, entry=None):
    """mlx-lm's own text Model call from token rows to logits, every cache a shim: the token embeddings as the table
    holds them (`hidden`; the call scales them), and every block's columns of the scaled per-layer embeddings. The
    sliding layers' mask is an input of its own."""
    text = model.language_model
    layers, size = text.model.layers, text.model.hidden_size_per_layer_input
    owners = [b for b in blocks(model) if layers[b.index].self_attn.has_kv]
    states = [state_inputs(b, T, types) for b in owners]
    mask = mx.zeros((1, 1, S, T), types["hidden"])
    args = [*_rows(text, S, types, "hidden"),
            ("layer_embeddings", None, mx.zeros((1, S, len(layers) * size), types["hidden"])),
            ("position", None, mx.array(0, mx.int32)), ("mask", None, mask), ("sliding_mask", None, mask),
            *(s for block_states in states for s in block_states)]

    def step(h, tokens, offset, mask, sliding_mask, *kv):
        caches = [StaticKV(k, v, offset, sliding_mask if layers[b.index].self_attn.is_sliding else mask,
                           window(text, layers[b.index]))
                  for b, k, v in zip(owners, kv[::2], kv[1::2], strict=True)]
        logits = text(None, cache=caches, input_embeddings=h,
                      per_layer_inputs=mx.unflatten(tokens, -1, (len(layers), size)))
        return (logits, *(a for c in caches for a in (c.keys, c.values)))
    unread = f"{PREFIX}model.embed_tokens_per_layer."
    params = {k: v for k, v in parameters(text, PREFIX).items() if not k.startswith(unread)}
    return Step(with_parameters(text, PREFIX, step), args,
                [("logits", None), *((f"{role}_out", state) for s in states for role, state, _ in s)], params)
