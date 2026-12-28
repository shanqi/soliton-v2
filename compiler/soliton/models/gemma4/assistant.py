"""The drafter of a gemma4 model, the `assistant` component's definition: mlx-vlm's `Gemma4AssistantDraftModel`, built
from mlx-lm's own layers, and the drafter checkpoint the component is authored from.

The drafter guesses the tokens that follow one the main model has given. It takes that token's embedding in the main
model's table, scaled as the main model scales it, and a hidden row: the main model's own at the position before, after
its final norm, or, for each further guess, the row the drafter itself gave with the last one. It joins the two and
projects them to its own width (`pre_projection`), and runs a few of the main model's kind of layers, which have no
keys and values: each attends over the KV cache of the main model's last block of its kind (sliding or full
attention). Every guess of a round is made at the position of the last row those caches hold, so nothing is written.
The final norm's output gives the next hidden row (`post_projection`) and the token.

The token comes from a head that looks at a part of the vocabulary. The tokens are split into clusters of as many each;
a score for each cluster (`masked_embedding.centroids`) picks the best few, and only their tokens are scored, by the
drafter's own embedding table. The program gives the clusters' scores and the row; the host picks the clusters and
scores the tokens (`ClusterHead` in the spec, `host.cluster_sample` in the bundle).

The component's checkpoint is an MLX drafter checkpoint: config.json with model_type `gemma4_assistant`, the drafter's
text config and its quantization, and the tensors by mlx-vlm's parameter names, projections quantized or not, with the
limits (limits.py) of a drafter trained with them. The guards refuse a drafter that is not the main model's: another
width of its rows, other key and value heads, or another vocabulary.

`Assistant` follows mlx-vlm 0.7.11 (https://github.com/Blaizzy/mlx-vlm, MIT License, Copyright © 2025 Prince Canuma):
the drafter's structure, parameter names and forward pass. Its license text is in THIRD_PARTY_NOTICES.md at the
repository's root."""
import copy
import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import gemma4_text

from soliton.authoring import ClusterHead, Component, ConfigKeys, EntryPoint, Guard, StateSpec
from soliton.models.loading import settings_problem
from soliton.trace.capture import parameters, with_parameters
from soliton.trace.plan import Block, Step

from . import trace
from .guards import HOST, KINDS, STORAGE, TRAINING, effective, kv_layers, text
from .limits import LIMITS, clipped
from .spec import BUCKETS

NAME = "assistant"
PREFIX = f"{NAME}."                                  # the traced modules' and the weight store's for its parameters
MODEL_TYPE = "gemma4_assistant"
DEFINITION = "mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant"
TABLE, ORDERING = "model.embed_tokens.weight", "masked_embedding.token_ordering"
OWNER = "text"                                       # the component whose KV caches the drafter reads
DEFAULTS = {"use_ordered_embeddings": False, "num_centroids": 2048, "centroid_intermediate_top_k": 32,
            "backbone_hidden_size": 1536, "tie_word_embeddings": True}               # mlx-vlm's


def settings(config):
    """The drafter's settings outside its text config, with mlx-vlm's defaults."""
    return {k: config.get(k, default) for k, default in DEFAULTS.items()}


def layer_args(config):
    """mlx-lm's arguments for the drafter's layers, none of which has keys and values of its own."""
    args = gemma4_text.ModelArgs.from_dict(copy.deepcopy(config["text_config"]))
    args.num_kv_shared_layers = args.num_hidden_layers
    return args


class Layers(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.layers = [gemma4_text.DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)


class Clusters(nn.Module):
    """The scores of the vocabulary's clusters. Their tokens' ids are the host's, and no parameter of this module."""

    def __init__(self, hidden, clusters):
        super().__init__()
        self.centroids = nn.Linear(hidden, clusters, bias=False)


class Assistant(nn.Module):
    """The drafter by mlx-vlm's parameter names, without its embedding table, which only the host reads."""

    def __init__(self, config):
        super().__init__()
        args, own = layer_args(config), settings(config)
        self.model = Layers(args)
        self.pre_projection = nn.Linear(2 * own["backbone_hidden_size"], args.hidden_size, bias=False)
        self.post_projection = nn.Linear(args.hidden_size, own["backbone_hidden_size"], bias=False)
        self.masked_embedding = Clusters(args.hidden_size, own["num_centroids"])

    def __call__(self, embeddings, hidden, kv, masks, position):
        """For (1, 1, D) rows of the main model's width: the next hidden row, the clusters' scores and the row their
        tokens are scored by. `kv` and `masks` give the keys and values, and the mask, of each kind of layer;
        `position` is that of the last row the caches hold."""
        h = self.pre_projection(mx.concatenate([embeddings, hidden], axis=-1))
        for layer in self.model.layers:
            h, _, _ = layer(h, masks[layer.layer_type], None, shared_kv=kv[layer.layer_type], offset=position)
        h = self.model.norm(h)
        return self.post_projection(h), self.masked_embedding.centroids(h), h


def held(name):
    """Whether a checkpoint's tensor is a parameter of Assistant, or a limit of one of its projections."""
    return name != ORDERING and not name.startswith(TABLE.removesuffix("weight"))


def limited(name):
    """(projection, limit) of a tensor name that holds a limit, or None."""
    path, _, limit = name.rpartition(".")
    return (path, limit) if limit in LIMITS else None


def quantized(config, names):
    """{path: its quantization} of the layers that the tensors `names` hold quantized: the config's entry for the path,
    or its defaults."""
    q = config.get("quantization") or {}
    paths = sorted(n.removesuffix(".scales") for n in names if n.endswith(".scales"))
    return {p: {k: (q[p] if isinstance(q.get(p), dict) else q)[k] for k in ("group_size", "bits")} for p in paths}


def built(config, names):
    """The drafter for a checkpoint's config and the names of its tensors, quantized and between limits where they are;
    its arrays are lazy (nothing is evaluated)."""
    drafter = Assistant(config)
    if paths := quantized(config, [n for n in names if held(n)]):
        nn.quantize(drafter, class_predicate=lambda path, _: paths.get(path, False))
    projections = {found[0] for n in names if held(n) and (found := limited(n))}
    for parent, module in list(drafter.named_modules()):
        between = {child: clipped(layer, {name: mx.array(0.0) for name in LIMITS})
                   for child, layer in module.children().items()
                   if isinstance(layer, nn.Linear | nn.QuantizedLinear) and f"{parent}.{child}".lstrip(".") in
                   projections}
        if between:
            module.update_modules(between)
    return drafter


def load(directory):
    """The drafter of the checkpoint in `directory`, its weights mapped lazily (mx.load reads nothing until a value is
    evaluated)."""
    directory = pathlib.Path(directory)
    weights = {}
    for path in sorted(directory.glob("*.safetensors")):
        weights.update({k: v for k, v in mx.load(str(path)).items() if held(k)})
    drafter = built(json.loads((directory / "config.json").read_text()), weights)
    drafter.load_weights(list(weights.items()), strict=True)
    return drafter


def lenders(main):
    """{layer type: the main model's block whose KV cache the drafter's layers of that type read}: the last with a
    cache of its own, which the main model's own later blocks read too."""
    a = effective(main)
    return {kind: i for i, kind in enumerate(a.layer_types[:kv_layers(a)])}


# The drafter checkpoint's guards (03-model-packages.md): each sees the drafter's config and tensors, and `main`, the
# main checkpoint's config.


def checkpoint_of(config, checkpoint, main):
    if config.get("model_type") != MODEL_TYPE:
        return f"model_type is {config.get('model_type')!r}; the assistant component reads a {MODEL_TYPE} checkpoint"
    if not isinstance(config.get("text_config"), dict):
        return "no text_config: a drafter checkpoint holds its layers' settings"
    return None


def read(check):
    """A guard over a config that guard assistant-checkpoint takes; it passes any other to that guard's refusal."""
    return lambda config, checkpoint, main: None if checkpoint_of(config, checkpoint, main) else \
        check(config, checkpoint, main)


@read
def layers(config, checkpoint, main):
    """The layers this module builds from mlx-lm's: dense, without per-layer embeddings, of the two kinds the main
    model's caches are of, their settings those mlx-lm hard-codes."""
    a, own = layer_args(config), config["text_config"]
    if a.enable_moe_block:
        return "enable_moe_block: mixture-of-experts layers are not supported"
    if a.hidden_size_per_layer_input:
        return "hidden_size_per_layer_input: a drafter's layers take no per-layer embeddings here"
    if own.get("num_kv_shared_layers") not in (None, 0, a.num_hidden_layers):
        return f"{own['num_kv_shared_layers']} of {a.num_hidden_layers} layers share a KV cache; every one must read " \
               "the main model's"
    if len(a.layer_types) != a.num_hidden_layers or set(a.layer_types) - set(KINDS):
        return f"layer types {', '.join(a.layer_types)} for {a.num_hidden_layers} layers (known: {', '.join(KINDS)})"
    if own.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        return f"hidden_activation is {own['hidden_activation']!r}; mlx-lm computes the tanh-approximated GELU"
    if own.get("attention_bias") or own.get("use_bidirectional_attention"):
        return "attention_bias or use_bidirectional_attention is set; mlx-lm's layers have neither"
    if own.get("use_double_wide_mlp"):
        return "use_double_wide_mlp: a drafter's layers are as wide as intermediate_size says"
    return None


@read
def matches_model(config, checkpoint, main):
    """The drafter reads the main model's rows, embeddings and caches, and guesses its tokens."""
    a, m, own = layer_args(config), effective(main), settings(config)
    pairs = {"backbone_hidden_size": (own["backbone_hidden_size"], m.hidden_size),
             "vocab_size": (a.vocab_size, m.vocab_size),
             "num_key_value_heads": (a.num_key_value_heads, m.num_key_value_heads),
             "head_dim": (a.head_dim, m.head_dim),
             "global_head_dim": (a.global_head_dim or a.head_dim, m.global_head_dim or m.head_dim),
             "sliding_window": (a.sliding_window, m.sliding_window)}
    differ = [f"{k} is {ours}, the main model's {theirs}" for k, (ours, theirs) in pairs.items() if ours != theirs]
    differ += [f"the rope settings of {kind} differ from the main model's" for kind in sorted(set(a.layer_types))
               if a.rope_parameters.get(kind) != m.rope_parameters.get(kind)]
    if missing := sorted(set(a.layer_types) - set(lenders(main))):
        differ.append(f"no block of the main model has a {', '.join(missing)} KV cache of its own")
    return f"the drafter is another model's: {'; '.join(differ)}" if differ else None


@read
def head(config, checkpoint, main):
    """The head is the clustered one, over clusters of as many tokens each, its table the drafter's own embedding."""
    own, vocab = settings(config), layer_args(config).vocab_size
    if not own["use_ordered_embeddings"]:
        return "use_ordered_embeddings is false: a drafter without a clustered head is not supported"
    if not own["tie_word_embeddings"]:
        return "tie_word_embeddings is false: a separate LM head is not supported"
    if vocab % own["num_centroids"] or not 0 < own["centroid_intermediate_top_k"] <= own["num_centroids"]:
        return f"{own['centroid_intermediate_top_k']} of {own['num_centroids']} clusters over {vocab} tokens"
    return None


def quantization_of(config, checkpoint, main):
    """The layers' settings are MLX affine, as Soliton reads them."""
    q = config.get("quantization")
    if not q:
        return "quantized tensors without quantization settings" if any(
            n.endswith(".scales") for n in checkpoint.tensors) else None
    if config.get("quantization_config") not in (None, q):
        return "quantization and quantization_config disagree"
    if q.get("mode", "affine") != "affine":
        return f"quantization mode {q['mode']!r} is not MLX affine"
    for path, own in quantized(config, checkpoint.tensors).items():
        if problem := settings_problem(own, path):
            return problem
    return None


def shape_of(table, bits=None):
    """The shapes of the drafter's embedding table's tensors, for its own shape and quantization."""
    base, (rows, width) = TABLE.removesuffix(".weight"), table
    if bits is None:
        return {TABLE: table}
    groups = (rows, width // bits["group_size"])
    return {TABLE: (rows, width * bits["bits"] // 32), f"{base}.scales": groups, f"{base}.biases": groups}


@read
def tensors(config, checkpoint, main):
    """The checkpoint's tensors are the drafter's, by name and shape: Assistant's parameters, a projection's limits all
    four or none, its embedding table and its clusters' token ids."""
    if not checkpoint.tensors or quantization_of(config, checkpoint, main):
        return None                                     # that guard refuses it, or there is nothing to compare
    names, a = list(checkpoint.tensors), layer_args(config)
    expected = {k: tuple(v.shape) for k, v in tree_flatten(built(config, names).parameters())}
    expected |= shape_of((a.vocab_size, a.hidden_size),
                         quantized(config, names).get(TABLE.removesuffix(".weight"))) | {ORDERING: (a.vocab_size,)}
    found = {k: tuple(shape) for k, (_, shape) in checkpoint.tensors.items()}
    problems = [f"{label} {', '.join(names[:3])}" + (f" (and {len(names) - 3} more)" if len(names) > 3 else "")
                for label, names in (("no", sorted(set(expected) - set(found))),
                                     ("unexpected", sorted(set(found) - set(expected))),
                                     ("misshapen", sorted(k for k in set(expected) & set(found)
                                                          if expected[k] != found[k]))) if names]
    return f"the tensors are not the drafter's: {'; '.join(problems)}" if problems else None


def guards(main):
    """The drafter's guards, each reading the main checkpoint's config `main` too."""
    def bound(check):
        return lambda config, checkpoint: check(config, checkpoint, main)
    return [Guard("assistant-checkpoint", bound(checkpoint_of)), Guard("assistant-layers", bound(layers)),
            Guard("assistant-matches-model", bound(matches_model)), Guard("assistant-head", bound(head)),
            Guard("assistant-quantization-understood", bound(quantization_of)),
            Guard("assistant-tensors", bound(tensors))]


BASE_CLASS = "a setting of other implementations' base class"
OTHER = "the main model's; the drafter reads no picture or sound"
WRAPPER = ConfigKeys(consumed=frozenset({"model_type", "text_config", "quantization", *DEFAULTS}), ignored={
    **HOST, **STORAGE,
    "quantization_config": "a copy of quantization; guard assistant-quantization-understood compares them",
    "architectures": BASE_CLASS, "transformers_version": "provenance only",
    "block_size": "mlx-vlm's default number of guesses a round; the runtime sets its own",
    "pad_token_id": "a tokenizer setting (host stage)",
    **dict.fromkeys(("audio_token_id", "boa_token_id", "boi_token_id", "eoa_token_id", "eoi_token_id",
                     "image_token_id", "video_token_id"), OTHER)})
LAYERS = ConfigKeys(consumed=frozenset(gemma4_text.ModelArgs.__dataclass_fields__), ignored={
    **HOST, **TRAINING, **STORAGE,
    **dict.fromkeys(("hidden_activation", "attention_bias", "use_bidirectional_attention"),
                    "checked by guard assistant-layers"),
    "use_cache": "a run-time flag of other implementations",
    **dict.fromkeys(("_name_or_path", "architectures", "chunk_size_feed_forward", "id2label", "is_encoder_decoder",
                     "label2id", "output_attentions", "output_hidden_states", "problem_type", "return_dict"),
                    BASE_CLASS)})


def config_levels(config):
    """The drafter config's levels: the wrapper, and text_config (its layers' settings)."""
    levels = [("", config, WRAPPER)]
    if isinstance(config.get("text_config"), dict):
        levels.append(("text_config.", text(config), LAYERS))
    return levels


def quantization(config, checkpoint):
    """The quantization of the drafter's layers and table, as a spec records it: the config's defaults, with an entry
    for each that differs from them and `false` for one stored unquantized. None when none is quantized."""
    found = quantized(config, checkpoint.tensors)
    if not found:
        return None
    defaults = {k: config["quantization"][k] for k in ("bits", "group_size")}
    plain = {n.removesuffix(".weight"): False for n, (_, shape) in checkpoint.tensors.items()
             if n.endswith(".weight") and len(shape) == 2 and n.removesuffix(".weight") not in found}
    overrides = {**{p: {"bits": s["bits"], "group_size": s["group_size"]} for p, s in found.items()
                    if {"bits": s["bits"], "group_size": s["group_size"]} != defaults}, **plain}
    spec = {"mode": config["quantization"].get("mode", "affine"), **defaults}
    return {**spec, "overrides": dict(sorted(overrides.items()))} if overrides else spec


def build(config, checkpoint, main):
    """The `assistant` component: the drafter as one block (kind `assistant`) that reads two of the text's KV caches;
    its entry points, one row each, `extend` (the first guess, from the main model's hidden row) and `draft` (each
    further one, from the drafter's own); and what the host does for its head."""
    a, own, lent = layer_args(config), settings(config), lenders(main)
    kinds = [kind for kind in KINDS if kind in a.layer_types]
    dims = {"hidden": a.hidden_size, "layers": a.num_hidden_layers, "vocab": a.vocab_size,
            "intermediate": a.intermediate_size, "attention_heads": a.num_attention_heads,
            "kv_heads": a.num_key_value_heads, "head_dim": a.head_dim, "backbone": own["backbone_hidden_size"]}
    states = [StateSpec("kv", [lent[kind]], ["k", "v"], [1, a.num_key_value_heads, "T", head_dim(a, kind)], "fp16",
                        "bucketed", "positional", a.sliding_window if KINDS[kind] == "sliding" else None, OWNER)
              for kind in kinds]
    return Component(NAME, "draft", DEFINITION, dims, {"pattern": [NAME], "repeat": 1},
                     [EntryPoint("extend", 1, list(BUCKETS)), EntryPoint("draft", 1, list(BUCKETS))], states,
                     cluster_head=ClusterHead(own["num_centroids"], own["centroid_intermediate_top_k"], PREFIX + TABLE,
                                              PREFIX + ORDERING))


def head_dim(a, kind):
    """The head dimension of a kind of layer."""
    return a.global_head_dim if kind == "full_attention" and a.global_head_dim else a.head_dim


# The trace plan (04-tracing.md): the whole drafter as the component's one block, beside the main model.


class Drafter(nn.Module):
    """The component's model as the tracer takes it: the drafter (parameters `assistant.…`) beside the main model's
    text model (mlx-lm's, `language_model.…`), whose final norm and caches' dtypes the component reads."""

    def __init__(self, assistant, main):
        super().__init__()
        self.assistant, self.language_model = assistant, main.language_model


def load_model(directory, main):
    """The component's model for tracing: the drafter of the checkpoint in `directory` beside `main`, mlx-lm's model of
    the main checkpoint (lazy, as the trace stage loads it)."""
    return Drafter(load(directory), main)


def blocks(model):
    return [Block(0, NAME, PREFIX, model)]


def types(model):
    """The dtype of the main model's rows, and the drafter's own (its weights'), in which it computes and reads the
    caches: the two checkpoints may be stored in different ones."""
    own = model.assistant.model.norm.weight.dtype
    return {"hidden": trace.types(model)["hidden"], "own": own, **dict.fromkeys(trace.ROLES, own)}


def block_step(block, S, T, types, entry=None):
    """The drafter over one row with capacity T: a token's row of the main model's table (`embeddings`, as the table
    holds it), a hidden row (`hidden`), and the caches of the main model's blocks that it reads. For `extend` the
    hidden row is the main model's, which its programs give before the final norm, so the step applies that norm
    first; for `draft` it is the drafter's own of the call before. The main model's rows are scaled and normed in its
    dtype."""
    model, main = block.module, block.module.language_model
    stack, kinds = main.model, [kind for kind in KINDS if any(x.layer_type == kind for x in
                                                              block.module.assistant.model.layers)]
    lent = {kind: i for i, kind in enumerate(main.args.layer_types) if stack.layers[i].self_attn.has_kv}
    first, own, width = entry == "extend", types["own"], stack.norm.weight.shape[0]
    args = [("embeddings", None, mx.zeros((1, S, width), types["hidden"])),
            ("hidden", None, mx.zeros((1, S, width), types["hidden"] if first else own)),
            ("position", None, mx.array(0, mx.int32)),
            *(("mask" if KINDS[kind] == "full" else "sliding_mask", None, mx.zeros((1, 1, S, T), own))
              for kind in kinds)]
    for kind in kinds:
        a = stack.layers[lent[kind]].self_attn
        args += [(f"{role}_{KINDS[kind]}", f"{role}[{lent[kind]}]",
                  mx.zeros((1, a.n_kv_heads, T, a.head_dim), types[role])) for role in trace.ROLES]

    def step(embeddings, hidden, position, *rest):
        masks, caches = dict(zip(kinds, rest, strict=False)), rest[len(kinds):]
        kv = dict(zip(kinds, zip(caches[::2], caches[1::2], strict=True), strict=True))
        return model.assistant((embeddings * stack.embed_scale).astype(own),
                               stack.norm(hidden).astype(own) if first else hidden, kv, masks, position)
    params = {**parameters(model.assistant, PREFIX),
              **(parameters(stack.norm, f"{trace.PREFIX}model.norm.") if first else {})}
    return Step(with_parameters(model, "", step), args,
                [("hidden_out", None), ("cluster_scores", None), ("cluster_rows", None)], params)


def stack_step(model, S, T, types, entry=None):
    """The whole component, which is its one block."""
    return block_step(blocks(model)[0], S, T, types, entry)
