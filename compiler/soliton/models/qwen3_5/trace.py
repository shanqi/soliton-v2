"""The qwen3_5 trace plan (04-tracing.md): the text decoder's blocks, each traced through mlx-lm's own mask helpers and
layer code against the state shims; the head, the final norm and the LM head as mlx-lm's TextModel applies them; and
the whole forward pass, mlx-lm's own TextModel call from embeddings to logits. A Gated DeltaNet block holds a conv
window (ArraysCache slot 0) and a recurrent state (slot 1); an attention block holds a KV cache."""
import mlx.core as mx
from mlx_lm.models import qwen3_5

from soliton.trace.capture import parameters, with_parameters
from soliton.trace.plan import Block, Step
from soliton.trace.shims import StaticArrays, StaticKV

PREFIX = "language_model."


def blocks(model):
    return [Block(i, "linear" if layer.is_linear else "full", f"{PREFIX}model.layers.{i}.", layer)
            for i, layer in enumerate(model.language_model.model.layers)]


def types(model):
    """mlx-lm's dtypes, from one stock decode step built lazily (nothing is evaluated): its hidden states and what its
    own caches hold."""
    text = model.language_model
    cache = text.make_cache()
    h = text.model.embed_tokens(mx.zeros((1, 1), mx.int32))
    text(None, cache=cache, input_embeddings=h)
    linear = next(c for c, layer in zip(cache, text.model.layers, strict=True) if layer.is_linear)
    full = next(c for c, layer in zip(cache, text.model.layers, strict=True) if not layer.is_linear)
    return {"hidden": h.dtype, "kv_k": full.keys.dtype, "kv_v": full.values.dtype, "conv": linear[0].dtype,
            "recurrent": linear[1].dtype}


def state_inputs(block, T, types):
    """The block's state inputs: [(role, state, example)]."""
    layer, i = block.module, block.index
    if block.kind == "linear":
        g = layer.linear_attn
        return [("conv", f"conv[{i}]", mx.zeros((1, g.conv_kernel_size - 1, g.conv_dim), types["conv"])),
                ("recurrent", f"recurrent[{i}]", mx.zeros((1, g.num_v_heads, g.head_v_dim, g.head_k_dim),
                                                          types["recurrent"]))]
    a = layer.self_attn
    return [(role, f"{role}[{i}]", mx.zeros((1, a.num_key_value_heads, T, a.head_dim), types[role]))
            for role in ("kv_k", "kv_v")]


def _position(S, T, types):
    return [("position", None, mx.array(0, mx.int32)), ("mask", None, mx.zeros((1, 1, S, T), types["hidden"]))]


def _lengths(S):
    """mlx-lm's own padding input for a prefill chunk (its real rows); a decode step has none."""
    return [("lengths", None, mx.array([S], mx.int32))] if S > 1 else []


def _shim(block, states, offset, mask, lengths):
    return (StaticArrays(states, lengths) if block.kind == "linear" else StaticKV(*states, offset, mask))


def _state_out(block, cache):
    return [cache[0], cache[1]] if block.kind == "linear" else [cache.keys, cache.values]


def _results(states):
    return [(f"{role}_out", state) for role, state, _ in states]


def block_step(block, S, T, types, entry=None):
    layer, states = block.module, state_inputs(block, T, types)
    hidden = ("hidden", None, mx.zeros((1, S, layer.input_layernorm.weight.shape[0]), types["hidden"]))
    if block.kind == "linear":
        args = [hidden, *_lengths(S), *states]

        def step(h, *rest):
            *lengths, conv, recurrent = rest
            cache = StaticArrays([conv, recurrent], lengths[0] if lengths else None)
            return (layer(h, mask=qwen3_5.create_ssm_mask(h, cache), cache=cache), *_state_out(block, cache))
    else:
        args = [hidden, *_position(S, T, types), *states]

        def step(h, offset, mask, keys, values):
            cache = StaticKV(keys, values, offset, mask)
            return (layer(h, mask=qwen3_5.create_attention_mask(h, cache), cache=cache), *_state_out(block, cache))
    return Step(with_parameters(layer, block.prefix, step), args, [("hidden_out", None), *_results(states)],
                parameters(layer, block.prefix))


def _head_modules(text):
    tied = text.args.tie_word_embeddings
    return {"model.norm": text.model.norm, **({"model.embed_tokens": text.model.embed_tokens} if tied
                                              else {"lm_head": text.lm_head})}


def head_step(model, S, types):
    """The tail of mlx-lm's TextModel call: its final norm, then the LM head (the tied embedding when it is tied)."""
    text = model.language_model

    def step(h):
        out = text.model.norm(h)
        return text.model.embed_tokens.as_linear(out) if text.args.tie_word_embeddings else text.lm_head(out)
    params = {k: v for path, m in _head_modules(text).items() for k, v in parameters(m, f"{PREFIX}{path}.").items()}
    hidden = text.model.norm.weight.shape[0]
    return Step(with_parameters(text, PREFIX, step), [("hidden", None, mx.zeros((1, S, hidden), types["hidden"]))],
                [("logits", None)], params)


def stack_step(model, S, T, types, entry=None):
    """mlx-lm's own TextModel call from embeddings to logits, every cache a shim."""
    text, stack = model.language_model, blocks(model)
    states = [state_inputs(b, T, types) for b in stack]
    hidden = text.model.norm.weight.shape[0]
    args = [("hidden", None, mx.zeros((1, S, hidden), types["hidden"])), *_position(S, T, types), *_lengths(S),
            *(s for block_states in states for s in block_states)]

    def step(h, offset, mask, *rest):
        lengths, rest = (rest[0], rest[1:]) if S > 1 else (None, rest)
        it = iter(rest)
        caches = [_shim(b, [next(it), next(it)], offset, mask, lengths) for b in stack]
        logits = text(None, cache=caches, input_embeddings=h)
        return (logits, *(t for b, c in zip(stack, caches, strict=True) for t in _state_out(b, c)))
    params = {k: v for k, v in parameters(text, PREFIX).items()
              if not k.startswith(f"{PREFIX}model.embed_tokens.") or text.args.tie_word_embeddings}
    return Step(with_parameters(text, PREFIX, step), args,
                [("logits", None), *(r for s in states for r in _results(s))], params)
