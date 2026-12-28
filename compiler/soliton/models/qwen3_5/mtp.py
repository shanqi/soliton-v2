"""The MTP head of a qwen3_5 checkpoint, the `mtp` component's definition (ADR-042, ADR-045, step 2.8): mlx-vlm's
`Qwen3_5MTPDraftModel` forward pass (its `_forward_hidden`) built from mlx-lm's own modules, so that the tracer sees
the primitives it sees in the text component; and the drafter checkpoint the component is authored from.

The head takes a token's embedding and a hidden state, norms each (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`),
joins and projects them (`fc`, 2D → D, no bias), runs one full-attention decoder layer with a KV cache of its own
(mlx-lm's `DecoderLayer`: gated attention with q and k norms and partial RoPE, then the MLP) and norms the result
(`norm`). At the main model's positions the hidden state is the main model's final-norm output (mlx-vlm's verifier
returns `self.model(...)`, which ends in the final norm); while drafting it is the head's own previous output. The
logits of a draft are the main model's LM head over the result, without the main model's final norm.

mlx-vlm's attention takes RoPE from position ids through an mRoPE class; for text the three sections share one
position, where mRoPE is the RoPE that mlx-lm's attention applies at its cache's offset (the parity test).

The component's checkpoint is an MLX drafter checkpoint, as `mlx_vlm.convert` splits the head from the model's
release (`mlx-community/Qwen3.8-27B-MTP-4bit`, the maintainer's choice in ADR-045): config.json with model_type
`qwen3_5_mtp`, the main model's text config and the quantization; the head's tensors by its parameter names, the
zero-centered norms already shifted, every projection MLX affine. The release's own layout (`mtp.` names, norms
centered at zero) sanitizes as mlx-vlm sanitizes it: the prefix dropped and 1 added to those norms. The guards refuse
a drafter that is not the main model's: another text config, more than one layer, embeddings of its own, a
projection left unquantized (P6 lowers quantized projections), or tensors other than the head's.

`MTPHead` and `sanitize` follow mlx-vlm 0.7.11 (https://github.com/Blaizzy/mlx-vlm, MIT License, Copyright © 2025
Prince Canuma): the head's structure, parameter names and forward pass, and the drafter's weight sanitizing. Its
license text is in THIRD_PARTY_NOTICES.md at the repository's root."""
import json
import pathlib
from dataclasses import fields, replace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

from soliton.authoring import Component, ConfigKeys, EntryPoint, Guard, StateSpec
from soliton.models.loading import BITS, GROUPS
from soliton.trace.capture import parameters, with_parameters
from soliton.trace.plan import Block, Step
from soliton.trace.shims import StaticKV

from .guards import GUARDED, TEXT, as_read, effective, text
from .spec import BUCKETS, PREFILL, VERIFY
from .trace import PREFIX as MAIN

PREFIX = "mtp."             # the release's names for the head's tensors, and the traced modules' for its parameters
MODEL_TYPE = "qwen3_5_mtp"  # mlx-vlm's drafter checkpoints
DEFINITION = "mlx_vlm.speculative.drafters.qwen3_5_mtp"
NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight",
         "norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")   # zero-centered in the release
CHECKED = sorted(set(GUARDED) - {"quantization_config"})    # text keys the main model's guards read, not mlx-lm


def layer_args(args):
    """The text arguments for the head's one layer: a full-attention layer (every layer is, at interval 1)."""
    return replace(args, num_hidden_layers=1, full_attention_interval=1)


class MTPHead(nn.Module):
    """The MTP head for `args` (mlx-lm's TextModelArgs of the checkpoint): `fc`, the two input norms, `layers` (one
    decoder layer) and `norm`, by mlx-vlm's parameter names."""

    def __init__(self, args):
        super().__init__()
        d, eps = args.hidden_size, args.rms_norm_eps
        self.fc = nn.Linear(2 * d, d, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(d, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(d, eps=eps)
        self.layers = [qwen3_5.DecoderLayer(layer_args(args), 0)]
        self.norm = nn.RMSNorm(d, eps=eps)

    def __call__(self, embeddings, hidden, cache=None, mask=None):
        """The head's output for (1, S, D) token embeddings and hidden states; `cache` its layer's KV cache (mlx-lm's
        protocol), `mask` mlx-lm's attention mask for it (made from the cache when not given)."""
        h = self.fc(mx.concatenate([self.pre_fc_norm_embedding(embeddings), self.pre_fc_norm_hidden(hidden)], axis=-1))
        if mask is None:
            mask = create_attention_mask(h, cache)
        h = self.layers[0](h, mask=mask, cache=cache)
        return self.norm(h)


def sanitize(weights):
    """The head's tensors as its parameters, as mlx-vlm's drafter sanitizes them: in the release's layout (`mtp.`
    names) the prefix dropped and 1 added to the zero-centered norm weights; in a drafter checkpoint's (the head's own
    names, the norms shifted at conversion) unchanged. ValueError for experts (MoE heads) or the two layouts mixed."""
    if len({key.startswith(PREFIX) for key in weights}) > 1:
        raise ValueError(f"the tensors mix the release's layout ({PREFIX}…) with a drafter checkpoint's")
    out = {}
    for key, value in weights.items():
        if ".experts." in key:
            raise ValueError(f"{key} is not a dense MTP head tensor")
        name = key.removeprefix(PREFIX)
        out[name] = value + 1.0 if key != name and name.endswith(NORMS) and value.ndim == 1 else value
    return out


def built(config):
    """The head for a drafter config, quantized as its config says; its arrays are lazy (nothing is evaluated)."""
    head = MTPHead(effective(config))
    if q := config.get("quantization"):
        nn.quantize(head, group_size=q["group_size"], bits=q["bits"], mode=q.get("mode", "affine"))
    return head


def load(directory):
    """The head of the drafter checkpoint in `directory`, quantized as its config says, its weights mapped lazily
    (mx.load reads nothing until a value is evaluated)."""
    directory = pathlib.Path(directory)
    weights = {}
    for path in sorted(directory.glob("*.safetensors")):
        weights.update(mx.load(str(path)))
    head = built(json.loads((directory / "config.json").read_text()))
    head.load_weights(list(sanitize(weights).items()), strict=True)
    return head


# The drafter checkpoint's guards (03-model-packages.md): each sees the drafter's config and tensors, and `main`, the
# main checkpoint's config.


def drafter(config, checkpoint, main):
    if config.get("model_type") != MODEL_TYPE:
        return (f"model_type is {config.get('model_type')!r}; the mtp component reads an MLX drafter checkpoint "
                f"(model_type {MODEL_TYPE}, as mlx_vlm.convert splits the head from the model's release)")
    if not isinstance(config.get("text_config"), dict):
        return "no text_config: a drafter checkpoint holds the main model's text config"
    return None


def one_layer(config, checkpoint, main):
    n = text(config).get("mtp_num_hidden_layers", 1)
    return None if n == 1 else f"mtp_num_hidden_layers is {n}; the head has one decoder layer"


def shared_embeddings(config, checkpoint, main):
    return ("mtp_use_dedicated_embeddings is true; the head shares the text component's embedding table"
            if text(config).get("mtp_use_dedicated_embeddings", False) else None)


def matches_model(config, checkpoint, main):
    """Every text setting mlx-lm builds the head with, and those the main model's guards check, as the main
    checkpoint has them; and the same tied embeddings."""
    ours, theirs = effective(config), effective(main)
    differ = [f.name for f in fields(ours) if f.name != "model_type"
              and as_read(getattr(ours, f.name)) != as_read(getattr(theirs, f.name))]
    differ += [k for k in CHECKED if as_read(text(config).get(k)) != as_read(text(main).get(k))]
    if config.get("tie_word_embeddings", False) != main.get("tie_word_embeddings", False):
        differ.append("tie_word_embeddings")
    return (f"{', '.join(differ)} differ from the main checkpoint's: the drafter is another model's head"
            if differ else None)


def quantization_of(config, checkpoint, main):
    q = config.get("quantization")
    if not q:
        return "no quantization: P6 lowers quantized projections, so the drafter's must be MLX affine"
    if config.get("quantization_config") not in (None, q):
        return "quantization and quantization_config disagree"
    if q.get("mode", "affine") != "affine" or q.get("bits") not in BITS or q.get("group_size") not in GROUPS:
        return f"quantization {q} is not MLX affine with bits {BITS} and a group size {GROUPS}"
    extra = sorted(k for k in q if k not in ("mode", "bits", "group_size"))
    if extra:
        return f"quantization entries {', '.join(extra)}: the drafter's projections must all take its defaults"
    return None


def tensors(config, checkpoint, main):
    """The tensors are the head's, by name and shape, every projection quantized with the config's defaults."""
    if config.get("model_type") != MODEL_TYPE or quantization_of(config, checkpoint, main):
        return None                     # guards drafter-checkpoint and mtp-quantization-understood refuse it
    expected = {k: tuple(v.shape) for k, v in tree_flatten(built(config).parameters())}
    found = {k: tuple(shape) for k, (_, shape) in checkpoint.tensors.items()}
    missing, unexpected = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
    misshapen = sorted(k for k in set(expected) & set(found) if expected[k] != found[k])
    problems = [f"{label} {', '.join(names[:3])}" + (f" (and {len(names) - 3} more)" if len(names) > 3 else "")
                for label, names in (("no", missing), ("unexpected", unexpected), ("misshapen", misshapen)) if names]
    return f"the tensors are not the head's: {'; '.join(problems)}" if problems else None


def guards(main):
    """The drafter's guards, each reading the main checkpoint's config `main` too."""
    def bound(check):
        return lambda config, checkpoint: check(config, checkpoint, main)
    return [Guard("drafter-checkpoint", bound(drafter)), Guard("mtp-one-layer", bound(one_layer)),
            Guard("mtp-shared-embeddings", bound(shared_embeddings)),
            Guard("mtp-matches-model", bound(matches_model)),
            Guard("mtp-quantization-understood", bound(quantization_of)), Guard("mtp-tensors", bound(tensors))]


MATCHED = "checked by guard mtp-matches-model, which requires the main checkpoint's value"
DRAFTER_TEXT = ConfigKeys(consumed=TEXT.consumed, ignored={        # the text level's reasons hold for the drafter's
    **TEXT.ignored,
    **dict.fromkeys(CHECKED, MATCHED),
    "quantization_config": "mlx-vlm reads the drafter's top-level quantization, never a copy in its text config",
    "mlp_only_layers": "which layers of a mixture-of-experts model keep a dense MLP; guard mtp-matches-model requires "
                       "the main checkpoint's num_experts, which guard dense-mlp requires to be none",
    "mtp_num_hidden_layers": "checked by guard mtp-one-layer",
    "mtp_use_dedicated_embeddings": "checked by guard mtp-shared-embeddings"})
DRAFTER = ConfigKeys(consumed=frozenset({"model_type", "text_config", "quantization"}), ignored={
    "quantization_config": "a copy of quantization; guard mtp-quantization-understood compares them",
    "block_size": "mlx-vlm's default number of drafts per cycle; the speculative driver sets its own depth "
                  "(ADR-042)",
    "tie_word_embeddings": "the main model's setting; guard mtp-matches-model compares it",
    "vision_config": "the vision tower's, which a drafter checkpoint does not hold"})


def config_levels(config):
    """The drafter config's levels: the wrapper, and text_config (the main model's settings)."""
    levels = [("", config, DRAFTER)]
    if isinstance(config.get("text_config"), dict):
        levels.append(("text_config.", config["text_config"], DRAFTER_TEXT))
    return levels


def quantization(config, checkpoint):
    """The quantization of every projection (guard mtp-quantization-understood allows no per-layer entries)."""
    q = config.get("quantization")
    return {"mode": q.get("mode", "affine"), "bits": q["bits"], "group_size": q["group_size"]} if q else None


def build(config, checkpoint, main):
    """The `mtp` component: the head as one block (kind `mtp`) with a KV cache on its one layer, bucketed like the
    text's; entry points `prefill` (S = 64, the prompt's rows), `extend` (S = 8, a verify call's accepted rows),
    `draft` (S = 1, from the head's own last output) and the bare head (S = 1, and extend's 8 rows)."""
    a = effective(config)
    dims = {"hidden": a.hidden_size, "layers": 1, "vocab": a.vocab_size, "intermediate": a.intermediate_size,
            "attention_heads": a.num_attention_heads, "kv_heads": a.num_key_value_heads, "head_dim": a.head_dim,
            "rotary_dims": int(a.head_dim * a.partial_rotary_factor)}
    states = [StateSpec("kv", [0], ["k", "v"], [1, a.num_key_value_heads, "T", a.head_dim], "fp16", "bucketed",
                        "positional")]
    entry_points = [EntryPoint("prefill", PREFILL, list(BUCKETS)), EntryPoint("extend", VERIFY, list(BUCKETS)),
                    EntryPoint("draft", 1, list(BUCKETS)), EntryPoint("head", 1)]
    return Component("mtp", "draft", DEFINITION, dims, {"pattern": ["mtp"], "repeat": 1}, entry_points, states)


# The trace plan (04-tracing.md): the component's one block and its bare head, over a Drafter.


class Drafter(nn.Module):
    """The mtp component's model as the tracer takes it: the head (parameters `mtp.…`) beside the main model's text
    model (mlx-lm's, `language_model.…`), whose final norm and LM head the component reads."""

    def __init__(self, head, main):
        super().__init__()
        self.mtp, self.language_model = head, main.language_model


def load_model(directory, main):
    """The component's model for tracing: the Drafter of the drafter checkpoint in `directory` beside `main`, mlx-lm's
    model of the main checkpoint (lazy, as the trace stage loads it)."""
    return Drafter(load(directory), main)


def blocks(model):
    return [Block(0, "mtp", PREFIX, model)]


def types(model):
    """mlx-lm's dtypes, from one lazy call of the head (nothing is evaluated): the main model's hidden rows and what
    the head's KV cache holds."""
    h = model.language_model.model.embed_tokens(mx.zeros((1, 1), mx.int32))
    cache = KVCache()
    model.mtp(h, h, cache=cache)
    return {"hidden": h.dtype, "kv_k": cache.keys.dtype, "kv_v": cache.values.dtype}


def _states(model, T, types):
    a = model.mtp.layers[0].self_attn
    return [(role, f"{role}[0]", mx.zeros((1, a.num_key_value_heads, T, a.head_dim), types[role]))
            for role in ("kv_k", "kv_v")]


def _rows(model, S, types):
    d = model.mtp.norm.weight.shape[0]
    return [(role, None, mx.zeros((1, S, d), types["hidden"])) for role in ("embeddings", "hidden")]


def _forward(model, main_rows):
    """The head over (embeddings, hidden, position, mask, keys, values) against the KV shim: its output and the next
    keys and values. With `main_rows`, the hidden rows are the main model's before its final norm, which it applies."""
    norm = model.language_model.model.norm

    def forward(e, h, offset, mask, keys, values):
        cache = StaticKV(keys, values, offset, mask)
        return model.mtp(e, norm(h) if main_rows else h, cache=cache), cache.keys, cache.values
    return forward


def _params(model, main_rows):
    norm = model.language_model.model.norm
    return {**parameters(model.mtp, PREFIX), **(parameters(norm, f"{MAIN}model.norm.") if main_rows else {})}


def _args(model, S, T, types):
    return [*_rows(model, S, types), ("position", None, mx.array(0, mx.int32)),
            ("mask", None, mx.zeros((1, 1, S, T), types["hidden"])), *_states(model, T, types)]


STATE_RESULTS = [("kv_k_out", "kv_k[0]"), ("kv_v_out", "kv_v[0]")]


def block_step(block, S, T, types, entry=None):
    """The head over S rows with capacity T: the token rows' embeddings (`embeddings`, the host's lookup of the main
    model's table) and the hidden rows (`hidden`). For `prefill` and `extend` the hidden rows are the main model's,
    which its programs give before the final norm, so the step applies the main model's final norm first; for `draft`
    they are the head's own last output."""
    model, main_rows = block.module, entry != "draft"
    return Step(with_parameters(model, "", _forward(model, main_rows)), _args(model, S, T, types),
                [("hidden_out", None), *STATE_RESULTS], _params(model, main_rows))


def _lm_head(model):
    """The main model's LM head as mlx-lm applies it (the tied embedding when it is tied), and its parameters."""
    text_model = model.language_model
    if text_model.args.tie_word_embeddings:
        table = text_model.model.embed_tokens
        return table.as_linear, parameters(table, f"{MAIN}model.embed_tokens.")
    return text_model.lm_head, parameters(text_model.lm_head, f"{MAIN}lm_head.")


def head_step(model, S, types):
    """The bare head over S rows: the main model's LM head without its final norm (mlx-vlm's draft logits)."""
    head, params = _lm_head(model)
    d = model.mtp.norm.weight.shape[0]
    return Step(with_parameters(model, "", head), [("hidden", None, mx.zeros((1, S, d), types["hidden"]))],
                [("logits", None)], params)


def stack_step(model, S, T, types, entry=None):
    """The whole component, token embeddings and hidden rows to logits: the head and the bare head in one function
    (a tiny config's composition check)."""
    main_rows, (head, params) = entry != "draft", _lm_head(model)
    forward = _forward(model, main_rows)

    def step(*args):
        out, keys, values = forward(*args)
        return head(out), keys, values
    return Step(with_parameters(model, "", step), _args(model, S, T, types), [("logits", None), *STATE_RESULTS],
                {**_params(model, main_rows), **params})
