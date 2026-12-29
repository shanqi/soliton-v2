"""The text model and the picture encoder of Google's mobile checkpoint (google/gemma-4-E2B-it-qat-mobile-ct), in the
compressed-tensors format its config.json describes: a 2- or 4-bit matrix as `weight_packed`, its codes plus 2^(b−1) in
32-bit words, the first in the lowest bits, which is MLX's own packing, beside `weight_shape`; an 8-bit one as the int8
codes `weight`; the scales of either as `weight_scale`; and, for a projection with 8-bit activations, their scales
`input_scale` and `output_scale`."""
import json
import pathlib
import re

import mlx.core as mx

from ..host import CHAT_TEMPLATE, TOKENIZER, host_files
from . import MobileError, affine, limits, quantization, write

TEXT, EMBEDDING, HEAD = "model.language_model.", "model.language_model.embed_tokens", "lm_head"
PICTURES = ("model.vision_tower.", "model.embed_vision.")
OPTIONAL = "generation_config.json"
ACTIVATIONS = 8


def whole(path):
    """Whether a safetensors file holds every byte its header states."""
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = file.read(min(size, path.stat().st_size))
    if len(header) < size:
        return False
    return path.stat().st_size >= 8 + size + max(
        (entry["data_offsets"][1] for name, entry in json.loads(header).items() if name != "__metadata__"), default=0)


def read(directory):
    """(config, tensors) of a checkpoint in the compressed-tensors format, its tensors still unread."""
    directory = pathlib.Path(directory)
    if not (directory / "config.json").is_file():
        raise MobileError(f"{directory} holds no config.json: not a checkpoint")
    config, index = json.loads((directory / "config.json").read_text()), directory / "model.safetensors.index.json"
    if (method := (config.get("quantization_config") or {}).get("quant_method")) != "compressed-tensors":
        raise MobileError(f"{directory}/config.json has the quantization method {method!r}, not 'compressed-tensors'")
    names = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else [
        "model.safetensors"]
    if missing := [name for name in names if not (directory / name).is_file()]:
        raise MobileError(f"{directory} lacks {', '.join(missing)}: the download is not complete")
    tensors = {}
    for name in names:
        if not whole(directory / name):
            raise MobileError(f"{directory / name} is shorter than its header states: the download is not complete")
        tensors |= mx.load(str(directory / name))
    return config, tensors


def stated(config):
    """[(module, or the pattern of modules, their bits)], as the config states them."""
    found = []
    for name, group in config["quantization_config"]["config_groups"].items():
        parts = {part: group.get(part) for part in ("weights", "input_activations", "output_activations")}
        for part, scheme in parts.items():
            if scheme and not (scheme["type"] == "int" and scheme["symmetric"] and not scheme.get("dynamic")):
                raise MobileError(f"the config's {name} has {part} that are not symmetric integers of a fixed scale")
            if scheme and part != "weights" and scheme["num_bits"] != ACTIVATIONS:
                raise MobileError(f"the config's {name} has {part} of {scheme['num_bits']} bits, not {ACTIVATIONS}")
        found += [(target, parts["weights"]["num_bits"]) for target in group["targets"] if parts["weights"]]
    return found


def modules(tensors, prefixes):
    """{module: {its tensor's own name: array}} of the modules under `prefixes`."""
    found = {}
    for name in sorted(tensors):
        if name.startswith(prefixes):
            module, _, own = name.rpartition(".")
            found.setdefault(module, {})[own] = tensors[name]
    return found


def codes(module, held):
    """(bits, the packed codes) of a quantized module, or None for one stored as numbers."""
    if "weight_packed" in held:
        words, shape = held["weight_packed"], held.get("weight_shape")
        if shape is None:
            raise MobileError(f"{module} has packed codes and no weight_shape")
        rows, columns = shape.tolist()
        bits = next((b for b in (2, 4, 8) if words.shape == (rows, columns * b // 32)), None)
        if bits is None:
            raise MobileError(f"{module} packs {rows} rows of {columns} codes in {words.shape[0]} rows of "
                              f"{words.shape[1]} words, which is not 2, 4 or 8 bits a code")
        return bits, words.view(mx.uint32)
    if held.get("weight") is not None and held["weight"].dtype == mx.int8:
        if held["weight"].shape[1] % 4:
            raise MobileError(f"{module} has {held['weight'].shape[1]} columns, which do not fill 32-bit words")
        return 8, (held["weight"].view(mx.uint8) ^ 128).view(mx.uint32)
    return None


def written(module, held, shape):
    """(bits or None, {tensor's own name: array}) of a module in MLX's form, its limits arrays of `shape`."""
    if zeros := [own for own in held if own.endswith("zero_point")]:
        raise MobileError(f"{module} has {zeros[0]}: only symmetric codes, whose zero is 0, are supported")
    if found := codes(module, held):
        bits, words = found
        if "weight_scale" not in held:
            raise MobileError(f"{module} has codes and no weight_scale")
        out = affine(words, held["weight_scale"], bits)
    elif "weight_scale" in held:
        raise MobileError(f"{module} has a weight_scale and no codes")
    else:
        bits, out = None, {own: a for own, a in held.items() if own not in ("input_scale", "output_scale")}
    scales = [held[own].item() for own in ("input_scale", "output_scale") if own in held]
    if len(scales) == 1:
        raise MobileError(f"{module} has the scale of its input or of its output, not both")
    if scales:
        half = 2 ** (ACTIVATIONS - 1)
        out |= limits(*((-half * s, (half - 1) * s) for s in scales), mx.bfloat16, shape)
    return bits, out


def converted(config, tensors, prefixes, renamed, shape=()):
    """({path: bits}, {name: array}) of the modules under `prefixes`, each named by `renamed`. The bits a module's
    tensors have must be those the config states, and every module the config names must be there."""
    schemes, held, bits, out = stated(config), modules(tensors, prefixes), {}, {}
    if missing := [t for t, _ in schemes if t.startswith(prefixes) and t not in held]:
        raise MobileError(f"the checkpoint lacks {len(missing)} modules its config names, {missing[0]} the first")
    for module, own in held.items():
        found, arrays = written(module, own, shape)
        named = next((b for t, b in schemes if t == module or t.startswith("re:") and re.match(t[3:], module)), None)
        if found != named:
            raise MobileError(f"{module} has {found or 'no'} bits by its tensors and {named or 'no'} by the config")
        path = renamed(module)
        if found:
            bits[path] = found
        out |= {f"{path}.{name}": a for name, a in arrays.items()}
    if not out:
        raise MobileError(f"the checkpoint holds no tensors under {' or '.join(prefixes)}")
    return bits, out


def tied(config, tensors):
    """Whether the LM head is the token embeddings: it has no tensors of its own, or a copy of theirs."""
    head = {name.removeprefix(HEAD): a for name, a in tensors.items() if name.startswith(f"{HEAD}.")}
    if not head:
        return bool(config.get("tie_word_embeddings", True))
    return all(EMBEDDING + own in tensors and mx.array_equal(a, tensors[EMBEDDING + own]).item()
               for own, a in head.items())


def mlx_config(config, bits, default):
    """The config of the MLX checkpoint: the source's, with MLX's quantization and the LM head tied."""
    out = {k: v for k, v in config.items() if k != "quantization_config"}
    out["text_config"] = {**config["text_config"], "tie_word_embeddings": True}
    return {**out, "tie_word_embeddings": True, "quantization": quantization(bits, default)}


def text(source, directory):
    """Write the text model of the mobile checkpoint in `source`, with its tokenizer and chat template."""
    config, tensors = read(source)
    if not tied(config, tensors):
        raise MobileError("the LM head is not a copy of the token embeddings, which Soliton's Gemma 4 uses as its head")
    # mlx-lm keeps a limit as an array of one value.
    bits, out = converted(config, tensors, (TEXT,), lambda m: m.replace(TEXT, "language_model.model.", 1), (1,))
    source = pathlib.Path(source)
    host_files(source)
    files = [source / name for name in (*TOKENIZER, CHAT_TEMPLATE, OPTIONAL) if (source / name).is_file()]
    write(directory, out, mlx_config(config, bits, 4), files)


def vision(source, directory):
    """Write the picture encoder of the mobile checkpoint in `source`. mlx-vlm keeps a projection's limits beside its
    `linear`, not in it, and every number in bfloat16."""
    config, tensors = read(source)
    bits, out = converted(config, tensors, PICTURES, lambda m: m.removeprefix("model."))
    out = {re.sub(r"\.linear\.(?=(in|out)put_)", ".", name): a if a.dtype == mx.uint32 else a.astype(mx.bfloat16)
           for name, a in out.items()}
    config = mlx_config(config, bits, 8)
    write(directory, out, {**config, "vision_config": {**config["vision_config"], "use_clipped_linears": True}})
