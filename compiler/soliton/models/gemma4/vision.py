"""The picture encoder of a gemma4 checkpoint, the `vision` component's definition: mlx-vlm's `VisionModel` and its
`embed_vision` projection, from a picture's patches to the rows that stand for its tokens in the text model.

A picture is resized so that its patches make whole pooling cells (3 × 3 patches in E2B), at most `max_patches` of them.
Each patch's pixels are projected and take a learned row for its column and one for its row; 16 blocks of attention over
every patch follow (sandwich norms, q, k and v norms, a rotary embedding whose two halves turn by the patch's column
and row, a gated GELU MLP, limits on both sides of every projection); each cell's patches are averaged into one row,
normed and projected to the text model's width.

The encoder here is one block of static shape. It takes, beside the patches, what mlx-vlm computes from their
positions, which the host makes (`ImageInputs` in the spec): the learned rows (`position_rows`), the cosines and sines
of the rotary embedding (`cos`, `sin`) and the attention mask (`key_mask`). It takes the patches cell by cell, the nine
of a cell in a row and the padding last, so that pooling is a mean over neighbouring rows whatever the picture's shape:
attention does not see the patches' order, only their positions. mlx-vlm masks the padding rows' own attention too; here
they attend to the picture, and nothing reads them.

The component is authored from a checkpoint that holds the encoder's tensors by mlx-vlm's names (`vision_tower.…`,
`embed_vision.…`), which may be the main checkpoint itself.

`VisionEncoder` and its parts follow mlx-vlm 0.7.11 (https://github.com/Blaizzy/mlx-vlm, MIT License, Copyright © 2025
Prince Canuma): the encoder's structure, parameter names and forward pass. Its license text is in
THIRD_PARTY_NOTICES.md at the repository's root."""
import json
import math
import pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from soliton.authoring import Component, ConfigKeys, EntryPoint, Guard, ImageInputs
from soliton.models.loading import BITS, GROUPS
from soliton.trace.capture import parameters, with_parameters
from soliton.trace.plan import Block, Step

from .limits import LIMITS

NAME = "vision"
PREFIX = f"{NAME}."                                  # the traced modules' and the weight store's for its parameters
TOWER, EMBED = "vision_tower.", "embed_vision."      # the checkpoint's names for the encoder's tensors
DEFINITION = "mlx_vlm.models.gemma4.vision"
POSITIONS = f"{TOWER}patch_embedder.position_embedding_table"
CHANNELS = 3

DEFAULTS = {"model_type": "gemma4_vision", "hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 16,
            "num_attention_heads": 12, "num_key_value_heads": 12, "head_dim": 64, "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh", "attention_bias": False, "default_output_length": 280,
            "patch_size": 16, "position_embedding_size": 10240, "pooling_kernel_size": 3,
            "use_clipped_linears": False, "standardize": False,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}      # mlx-vlm's VisionConfig's


def settings(config):
    """The encoder's settings as mlx-vlm reads them: `vision_config`, with its defaults."""
    return {**DEFAULTS, **{k: v for k, v in (config.get("vision_config") or {}).items() if v is not None}}


def max_patches(s):
    """The patches of the largest picture: `default_output_length` cells."""
    return s["default_output_length"] * s["pooling_kernel_size"] ** 2


class Projection(nn.Module):
    """mlx-vlm's ClippableLinear: a projection without a bias, its input and output held between limits where the model
    was trained with them."""

    def __init__(self, inputs, outputs, clipped):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs, bias=False)
        self.clipped = clipped
        if clipped:
            for name in LIMITS:
                self[name] = mx.array(math.inf if name.endswith("max") else -math.inf)

    def __call__(self, x):
        if not self.clipped:
            return self.linear(x)
        y = self.linear(mx.clip(x, self.input_min, self.input_max))
        return mx.clip(y, self.output_min, self.output_max)


def turned(x):
    """(−b, a, −d, c) of x's last axis in quarters a, b, c, d: each half rotated on its own, one for the patch's
    column and one for its row."""
    a, b, c, d = mx.split(x, 4, axis=-1)
    return mx.concatenate([-b, a, -d, c], axis=-1)


class Attention(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.heads, self.head_dim, self.eps = s["num_attention_heads"], s["head_dim"], 1e-6
        width, clipped = self.heads * self.head_dim, s["use_clipped_linears"]
        self.q_proj, self.k_proj, self.v_proj = (Projection(s["hidden_size"], width, clipped) for _ in range(3))
        self.o_proj = Projection(width, s["hidden_size"], clipped)
        self.q_norm, self.k_norm = (nn.RMSNorm(self.head_dim, eps=self.eps) for _ in range(2))

    def __call__(self, x, cos, sin, mask):
        q, k, v = (p(x).reshape(*x.shape[:2], self.heads, self.head_dim) for p in (self.q_proj, self.k_proj,
                                                                                   self.v_proj))
        q, k, v = self.q_norm(q), self.k_norm(k), mx.fast.rms_norm(v, None, self.eps)
        q, k = (y * cos + turned(y) * sin for y in (q, k))
        q, k, v = (y.transpose(0, 2, 1, 3) for y in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1))


class MLP(nn.Module):
    def __init__(self, s):
        super().__init__()
        d, hidden, clipped = s["hidden_size"], s["intermediate_size"], s["use_clipped_linears"]
        self.gate_proj, self.up_proj = Projection(d, hidden, clipped), Projection(d, hidden, clipped)
        self.down_proj = Projection(hidden, d, clipped)

    def __call__(self, x):
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, s):
        super().__init__()
        d, eps = s["hidden_size"], s["rms_norm_eps"]
        self.self_attn, self.mlp = Attention(s), MLP(s)
        self.input_layernorm, self.post_attention_layernorm = nn.RMSNorm(d, eps=eps), nn.RMSNorm(d, eps=eps)
        self.pre_feedforward_layernorm, self.post_feedforward_layernorm = nn.RMSNorm(d, eps=eps), nn.RMSNorm(d, eps=eps)

    def __call__(self, x, cos, sin, mask):
        x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), cos, sin, mask))
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class PatchEmbedder(nn.Module):
    """The patches' projection. The learned rows of the positions are the host's to look up: the table is a parameter
    of mlx-vlm's module, and none of this one's."""

    def __init__(self, s):
        super().__init__()
        self.input_proj = nn.Linear(CHANNELS * s["patch_size"] ** 2, s["hidden_size"], bias=False)


class Layers(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.layers = [Layer(s) for _ in range(s["num_hidden_layers"])]


class Tower(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.patch_embedder, self.encoder = PatchEmbedder(s), Layers(s)


class Embedder(nn.Module):
    """mlx-vlm's MultimodalEmbedder: a norm without a scale, then the projection to the text model's width."""

    def __init__(self, s, width):
        super().__init__()
        self.eps = 1e-6
        self.embedding_projection = nn.Linear(s["hidden_size"], width, bias=False)

    def __call__(self, x):
        return self.embedding_projection(mx.fast.rms_norm(x, None, self.eps))


class VisionEncoder(nn.Module):
    """The encoder for the settings `s`, its rows `width` wide."""

    def __init__(self, s, width):
        super().__init__()
        self.cell = s["pooling_kernel_size"] ** 2
        self.vision_tower, self.embed_vision = Tower(s), Embedder(s, width)

    def __call__(self, patches, position_rows, cos, sin, mask):
        """The rows (1, N / 9, width) of N patches (1, N, 3 · patch²), pixels from −1 to 1, cell by cell; `cos` and
        `sin` (1, N, 1, head_dim), `mask` (1, 1, 1, N) added to the scores of each key."""
        x = self.vision_tower.patch_embedder.input_proj(patches) + position_rows
        for layer in self.vision_tower.encoder.layers:
            x = layer(x, cos, sin, mask)
        b, n, d = x.shape
        pooled = x.reshape(b, n // self.cell, self.cell, d).mean(axis=2)
        return self.embed_vision(pooled * d ** 0.5)


def held(name):
    """Whether a checkpoint's tensor is one of the encoder's parameters."""
    return name.startswith((TOWER, EMBED)) and name != POSITIONS


def built(config, quantized=()):
    """The encoder for a checkpoint's config, each projection in `quantized` ({path: its settings}) quantized; its
    arrays are lazy (nothing is evaluated)."""
    encoder = VisionEncoder(settings(config), config["text_config"]["hidden_size"])
    if quantized:
        nn.quantize(encoder, class_predicate=lambda path, _: quantized.get(path, False))
    return encoder


def projections(config, names):
    """{path: its quantization} of the encoder's projections that the tensors `names` hold quantized: the config's
    entry for the path, or its defaults."""
    q = config.get("quantization") or {}
    paths = sorted(n.removesuffix(".scales") for n in names if held(n) and n.endswith(".scales"))
    return {p: {k: (q[p] if isinstance(q.get(p), dict) else q)[k] for k in ("group_size", "bits")} for p in paths}


def load(directory):
    """The encoder of the checkpoint in `directory`, its weights mapped lazily (mx.load reads nothing until a value is
    evaluated)."""
    directory = pathlib.Path(directory)
    weights = {}
    for path in sorted(directory.glob("*.safetensors")):
        weights.update({k: v for k, v in mx.load(str(path)).items() if held(k)})
    config = json.loads((directory / "config.json").read_text())
    encoder = built(config, projections(config, weights))
    encoder.load_weights(list(weights.items()), strict=True)
    return encoder


# The guards of the checkpoint the component is authored from (03-model-packages.md): each sees its config and tensors,
# and `main`, the main checkpoint's config.


def vision(config, checkpoint, main):
    if not isinstance(config.get("vision_config"), dict):
        return "no vision_config: the checkpoint has no picture encoder"
    kind = settings(config)["model_type"]
    return None if kind == "gemma4_vision" else f"vision_config is a {kind}, not a gemma4_vision"


def matches_model(config, checkpoint, main):
    """The encoder's rows are the main model's: its width, and a token of its vocabulary that they stand for."""
    ours, theirs = (c.get("text_config", {}).get("hidden_size") for c in (config, main))
    if ours != theirs:
        return f"the encoder makes rows of {ours} values; the main model's are {theirs} wide"
    if main.get("image_token_id") is None:
        return "the main checkpoint names no image_token_id: its text model reads no picture"
    return None


def layout(config, checkpoint, main):
    """The encoder this module defines: attention over whole head counts, pooled cells, no standardized rows."""
    s = settings(config)
    if s["num_key_value_heads"] != s["num_attention_heads"]:
        return f"{s['num_key_value_heads']} key and value heads for {s['num_attention_heads']} query heads"
    if s["head_dim"] % 4:
        return f"a head dimension of {s['head_dim']} does not split into two halves to rotate"
    if s["standardize"]:
        return "standardize is true: the encoder's rows are not shifted and scaled here"
    if s["hidden_activation"] != "gelu_pytorch_tanh":
        return f"hidden_activation is {s['hidden_activation']!r}; mlx-vlm computes the tanh-approximated GELU"
    if s["attention_bias"]:
        return "attention_bias is true; mlx-vlm's projections have no bias"
    return None


def positions(config, checkpoint, main):
    """The rotary embedding mlx-vlm computes, and a learned row for each column and row a picture can have."""
    s = settings(config)
    rope = s["rope_parameters"]
    if rope.get("rope_type", "default") != "default":
        return f"rope type {rope['rope_type']!r}: mlx-vlm rotates by the default frequencies"
    longest = s["default_output_length"] * s["pooling_kernel_size"]
    if s["position_embedding_size"] < longest:
        return f"{s['position_embedding_size']} learned positions for a picture of up to {longest} patches a side"
    return None


def quantization_of(config, checkpoint, main):
    """The projections' settings are MLX affine, as Soliton reads them."""
    q = config.get("quantization")
    if not q:
        return "quantized tensors without quantization settings" if any(
            held(n) and n.endswith(".scales") for n in checkpoint.tensors) else None
    if q.get("mode", "affine") != "affine":
        return f"quantization mode {q['mode']!r} is not MLX affine"
    for path, own in projections(config, checkpoint.tensors).items():
        if own["bits"] not in BITS or own["group_size"] not in GROUPS:
            return f"{path} has bits {own['bits']} and group size {own['group_size']} (Soliton reads {BITS} bits, " \
                   f"groups {GROUPS})"
    return None


def tensors(config, checkpoint, main):
    """The checkpoint's tensors are the encoder's, by name and shape, and the learned positions'."""
    if not checkpoint.tensors or vision(config, checkpoint, main) or quantization_of(config, checkpoint, main):
        return None                                     # the other guards refuse it, or there is nothing to compare
    s = settings(config)
    expected = {k: tuple(v.shape) for k, v in
                tree_flatten(built(config, projections(config, checkpoint.tensors)).parameters())}
    expected[POSITIONS] = (2, s["position_embedding_size"], s["hidden_size"])
    found = {k: tuple(shape) for k, (_, shape) in checkpoint.tensors.items() if held(k) or k == POSITIONS}
    problems = [f"{label} {', '.join(names[:3])}" + (f" (and {len(names) - 3} more)" if len(names) > 3 else "")
                for label, names in (("no", sorted(set(expected) - set(found))),
                                     ("unexpected", sorted(set(found) - set(expected))),
                                     ("misshapen", sorted(k for k in set(expected) & set(found)
                                                          if expected[k] != found[k]))) if names]
    return f"the tensors are not the encoder's: {'; '.join(problems)}" if problems else None


def guards(main):
    """The component's guards, each reading the main checkpoint's config `main` too."""
    def bound(check):
        return lambda config, checkpoint: check(config, checkpoint, main)
    return [Guard("vision-config", bound(vision)), Guard("vision-matches-model", bound(matches_model)),
            Guard("vision-layout", bound(layout)), Guard("vision-positions", bound(positions)),
            Guard("vision-quantization-understood", bound(quantization_of)), Guard("vision-tensors", bound(tensors))]


TEXT_SETTING = "the text model's; only its hidden_size is the encoder's (guard vision-matches-model)"
WRAPPER = ConfigKeys(consumed=frozenset({"vision_config", "text_config", "quantization"}), ignored={
    "quantization_config": "read only without quantization: mlx-vlm quantizes from quantization"})
VISION = ConfigKeys(consumed=frozenset(DEFAULTS) - {"attention_bias", "hidden_activation", "standardize",
                                                    "num_key_value_heads", "model_type"}, ignored={
    **dict.fromkeys(("attention_bias", "hidden_activation", "standardize", "num_key_value_heads"),
                    "checked by guard vision-layout"),
    "model_type": "checked by guard vision-config",
    "global_head_dim": "mlx-vlm reads head_dim; every block has the same",
    "max_position_embeddings": "of other implementations; position_embedding_size sizes the learned positions",
    "attention_dropout": "training only", "initializer_range": "training only",
    **dict.fromkeys(("dtype", "torch_dtype"), "the checkpoint's storage dtype; the weight store reads each tensor's "
                                              "own"),
    **dict.fromkeys(("_name_or_path", "architectures", "chunk_size_feed_forward", "id2label", "is_encoder_decoder",
                     "label2id", "output_attentions", "output_hidden_states", "problem_type", "return_dict"),
                    "a setting of other implementations' base class")})


def config_levels(config):
    """The levels of the config that the encoder reads: the wrapper's own keys, and vision_config. The rest of the
    wrapper is the main model's, which its own guards read when it is the same checkpoint."""
    levels = [("", {k: v for k, v in config.items() if k in WRAPPER.consumed | set(WRAPPER.ignored)}, WRAPPER)]
    if isinstance(config.get("vision_config"), dict):
        levels.append(("vision_config.", config["vision_config"], VISION))
    return levels


def quantization(config, checkpoint):
    """The quantization of the encoder's projections, as a spec records it: the config's defaults, with an entry for
    every projection that differs from them and `false` for one stored unquantized. None when none is quantized."""
    found = projections(config, checkpoint.tensors)
    if not found:
        return None
    defaults = {k: config["quantization"][k] for k in ("bits", "group_size")}
    plain = {n.removesuffix(".weight"): False for n, (_, shape) in checkpoint.tensors.items()
             if held(n) and n.endswith(".weight") and len(shape) == 2 and n.removesuffix(".weight") not in found}
    overrides = {**{p: {"bits": s["bits"], "group_size": s["group_size"]} for p, s in found.items()
                    if {"bits": s["bits"], "group_size": s["group_size"]} != defaults}, **plain}
    spec = {"mode": config["quantization"].get("mode", "affine"), **defaults}
    return {**spec, "overrides": dict(sorted(overrides.items()))} if overrides else spec


def build(config, checkpoint, main):
    """The `vision` component: the encoder as one block (kind `encoder`), its entry point `encode` over the patches of
    the largest picture, and what the host makes from a picture for it."""
    s = settings(config)
    side, cell, n = s["patch_size"], s["pooling_kernel_size"], max_patches(s)
    dims = {"hidden": s["hidden_size"], "layers": s["num_hidden_layers"], "intermediate": s["intermediate_size"],
            "attention_heads": s["num_attention_heads"], "head_dim": s["head_dim"], "patches": n,
            "rows": n // cell ** 2, "output": config["text_config"]["hidden_size"]}
    image = ImageInputs(patch=side, cell=cell, patches=n, positions=PREFIX + POSITIONS, rotary_dims=s["head_dim"],
                        rotary_base=float(s["rope_parameters"].get("rope_theta", 100.0)))
    return Component(NAME, "encoder", DEFINITION, dims, {"pattern": ["encoder"], "repeat": 1},
                     [EntryPoint("encode", n)], [], image=image)


# The trace plan (04-tracing.md): the whole encoder as the component's one block.


class Pictures(nn.Module):
    """The component's model as the tracer takes it: the encoder, its parameters `vision.…`."""

    def __init__(self, encoder):
        super().__init__()
        self.vision = encoder


def load_model(directory, main):
    """The component's model for tracing: the encoder of the checkpoint in `directory`."""
    return Pictures(load(directory))


def blocks(model):
    return [Block(0, "encoder", PREFIX, model)]


def types(model):
    """The dtype the encoder computes in: its weights'."""
    return {"hidden": model.vision.vision_tower.encoder.layers[0].input_layernorm.weight.dtype}


def block_step(block, S, T, types, entry=None):
    """The encoder over S patches."""
    model, dtype = block.module.vision, types["hidden"]
    first = model.vision_tower.encoder.layers[0].self_attn
    pixels, d = model.vision_tower.patch_embedder.input_proj.weight.shape[1], first.o_proj.linear.weight.shape[0]
    args = [("hidden", None, mx.zeros((1, S, pixels), dtype)), ("position_rows", None, mx.zeros((1, S, d), dtype)),
            *((role, None, mx.zeros((1, S, 1, first.head_dim), dtype)) for role in ("cos", "sin")),
            ("key_mask", None, mx.zeros((1, 1, 1, S), dtype))]
    return Step(with_parameters(model, PREFIX, model), args, [("hidden_out", None)], parameters(model, PREFIX))


def stack_step(model, S, T, types, entry=None):
    """The whole component, which is its one block."""
    return block_step(blocks(model)[0], S, T, types, entry)
