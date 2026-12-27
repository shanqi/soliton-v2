"""What mlx-lm's loader makes of a checkpoint, read from its config and its tensors' headers alone (no weights are
made): the module it builds the config with, the tensor names its sanitize gives, and each layer's quantization. The
model packages' guards and specs share it; `build(config)` is a family's own way of building mlx-lm's model."""
import functools
import json

import mlx.core as mx
from mlx_lm import utils

BITS, GROUPS = (2, 4, 8), (32, 64, 128)
SAFETENSORS_DTYPES = {"U8": mx.uint8, "U32": mx.uint32, "F16": mx.float16, "BF16": mx.bfloat16, "F32": mx.float32}


def module_of(config):
    """The mlx_lm.models module mlx-lm builds the config with: its model_type, remapped by architecture or by name."""
    model_type = config.get("model_type")
    archs = config.get("architectures") or ()
    for arch in (archs,) if isinstance(archs, str) else archs:
        if (remapped := utils.MODEL_ARCHITECTURE_REMAPPING.get((model_type, arch))) is not None:
            return remapped
    return utils.MODEL_REMAPPING.get(model_type, model_type)


class TensorHeader:
    """A tensor known by its header alone: enough for mlx-lm's sanitize (renaming, moving the conv axis, shifting
    norms) and for its quantization inference."""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), dtype

    @property
    def ndim(self):
        return len(self.shape)

    def moveaxis(self, source, destination):
        dims = list(self.shape)
        dims.insert(destination, dims.pop(source))
        return TensorHeader(dims, self.dtype)

    def __add__(self, other):
        return self


def _key(config, checkpoint):
    return json.dumps(config, sort_keys=True), tuple(sorted((k, v[0], tuple(v[1])) for k, v in
                                                            checkpoint.tensors.items()))


def sanitized(build, config, checkpoint):
    """mlx-lm's model for the config, built lazily (no weights are made), and the checkpoint's tensors as its sanitize
    names them: the names mlx-lm's loader loads and quantizes by."""
    return _sanitized(build, *_key(config, checkpoint))


@functools.lru_cache(maxsize=4)
def _sanitized(build, config_json, shapes):
    model = build(json.loads(config_json))
    headers = {name: TensorHeader(shape, SAFETENSORS_DTYPES.get(dtype)) for name, dtype, shape in shapes}
    return model, model.sanitize(headers)


def quantized_layers(build, config, checkpoint):
    """{module path: its quantization settings, or False} as mlx-lm's loader decides them, over the tensor names its
    sanitize gives: the config's entry for the path; else, where the checkpoint has the layer's scales, the settings
    mlx-lm infers from its tensors; else False for a quantizable layer stored unquantized. Empty without tensors."""
    return dict(_quantized_layers(build, *_key(config, checkpoint))) if checkpoint.tensors else {}


@functools.lru_cache(maxsize=4)
def _quantized_layers(build, config_json, shapes):
    q = json.loads(config_json).get("quantization") or {}
    model, tensors = _sanitized(build, config_json, shapes)
    found = []
    for path, module in model.named_modules():
        if path in q:
            found.append((path, q[path]))
        elif hasattr(module, "to_quantized") and f"{path}.scales" in tensors:
            found.append((path, utils.infer_quant_config(path, module, tensors)))
        elif hasattr(module, "to_quantized") and f"{path}.weight" in tensors:
            found.append((path, False))
    return tuple(found)


def settings_problem(q, where):
    """Why Soliton does not read quantization settings `q`, or None."""
    if q.get("mode", "affine") != "affine":
        return f"{where} mode {q.get('mode')!r} is not MLX affine"
    if q.get("bits") not in BITS or q.get("group_size") not in GROUPS:
        return f"{where} has bits {q.get('bits')} and group size {q.get('group_size')} (Soliton reads {BITS} bits, " \
               f"groups {GROUPS})"
    return None


def quantization_problem(build, config, text, checkpoint):
    """Why Soliton does not read what mlx-lm's loader quantizes with, or None. That is `quantization` (with per-layer
    entries); without it, quantization_config (of the config or of its `text` level) or hf_quant_config.json, formats
    Soliton does not read; and each quantized layer's settings as mlx-lm infers them from the tensors, which must be
    affine as well."""
    q = config.get("quantization")
    copies = [c for c in (config.get("quantization_config"), text.get("quantization_config")) if c]
    if not q:
        if copies:
            return ("quantization_config without quantization: mlx-lm quantizes from it in a format Soliton does not "
                    "read")
        if "hf_quant_config.json" in checkpoint.files:
            return ("hf_quant_config.json without quantization: mlx-lm quantizes from it in a format Soliton does not "
                    "read")
        if any(name.endswith(".scales") for name in checkpoint.tensors):
            return "quantized tensors without quantization settings"
        return None
    if any(c != q for c in copies):
        return "quantization and quantization_config disagree"
    for key, value in q.items():
        if isinstance(value, dict) and (problem := settings_problem(value, f"the entry for {key}")):
            return problem
        if key not in ("mode", "bits", "group_size") and not isinstance(value, dict) and value is not False:
            return f"quantization entry {key} = {value!r} is neither settings nor false"
    if problem := settings_problem(q, "quantization"):
        return problem
    for path, settings in quantized_layers(build, config, checkpoint).items():
        if settings and (problem := settings_problem(settings, f"layer {path}, as its tensors are packed,")):
            return problem
    return None


def quantization_spec(build, config, checkpoint):
    """The quantization mlx-lm's loader applies, as a spec records it: the config's defaults, with an entry for every
    layer whose settings differ from them (the config's own entries, and those inferred from the tensors)."""
    q = config.get("quantization")
    if not q:
        return None
    defaults = {"bits": q["bits"], "group_size": q["group_size"]}
    entries = {k: v for k, v in q.items() if k not in ("mode", "bits", "group_size")}
    entries |= {path: s for path, s in quantized_layers(build, config, checkpoint).items() if path not in entries}
    overrides = {path: (False if s is False else {"bits": s["bits"], "group_size": s["group_size"]})
                 for path, s in sorted(entries.items())
                 if s is False or {"bits": s["bits"], "group_size": s["group_size"]} != defaults}
    spec = {"mode": q.get("mode", "affine"), **defaults}
    return {**spec, "overrides": overrides} if overrides else spec
