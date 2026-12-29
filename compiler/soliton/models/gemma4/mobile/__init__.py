"""Gemma 4 E2B as Google trained it for mobile, written as the MLX checkpoints `soliton convert` reads. Google publishes
the text model and the picture encoder in the compressed-tensors format, and the drafter that goes with them only inside
a LiteRT-LM file, as a Core AI program. One command writes each (README.md at the repository's root has the whole
recipe):

    python -m soliton.models.gemma4.mobile text CHECKPOINT -o DIRECTORY
    python -m soliton.models.gemma4.mobile vision CHECKPOINT -o DIRECTORY
    python -m soliton.models.gemma4.mobile assistant FILE.litertlm --config CONFIG.json -o DIRECTORY

Nothing is quantized here: every weight keeps the integer code it was trained with, in 2, 4 or 8 bits, and its scale;
only the form changes. A code q of b bits, −2^(b−1) ≤ q < 2^(b−1), times its row's scale s is MLX's affine form with
the code q + 2^(b−1), the scale s in every group of 64 and the bias −2^(b−1)·s. The scales of the 8-bit activations
become the limits of limits.py. One matrix is not kept bit for bit: the picture encoder's last projection, which Google
stores in float32 beside a bfloat16 encoder, is rounded to bfloat16."""
import json
import pathlib
import shutil

import mlx.core as mx

from ..limits import LIMITS

GROUP = 64


class MobileError(ValueError):
    """A source that cannot be written as an MLX checkpoint, with the reason."""


def affine(words, scales, bits):
    """MLX's affine form of a matrix: its codes, packed in the uint32 `words` as MLX packs them, and its `scales`, one
    a row or one for each of a row's equal parts."""
    groups, parts = words.shape[1] * 32 // bits // GROUP, scales.shape[1]
    if words.shape[1] * 32 != groups * GROUP * bits or groups % parts:
        raise MobileError(f"{words.shape[1] * 32 // bits} columns with {parts} scales a row do not split into groups "
                          f"of {GROUP} of one scale each")
    scales = mx.repeat(scales, groups // parts, axis=1)
    return {"weight": words, "scales": scales, "biases": -(2 ** (bits - 1)) * scales}


def limits(inputs, outputs, dtype, shape=()):
    """The limits of a projection, from the (least, greatest) value of its input and of its output."""
    return {name: mx.full(shape, value, dtype) for name, value in zip(LIMITS, (*inputs, *outputs), strict=True)}


def quantization(bits, default):
    """The config's entry for layers of `bits` ({path: bits}), each that differs from `default` named."""
    return {"group_size": GROUP, "bits": default, "mode": "affine",
            **{path: {"group_size": GROUP, "bits": b} for path, b in sorted(bits.items()) if b != default}}


def write(directory, tensors, config, files=()):
    """A new checkpoint of `tensors`, `config` and copies of `files` in `directory`. The config is written last: without
    it the directory is not a checkpoint, so an interrupted run leaves none that looks whole."""
    directory = pathlib.Path(directory)
    if directory.exists():
        raise MobileError(f"{directory} exists already; name a new directory")
    directory.mkdir(parents=True)
    mx.save_safetensors(str(directory / "model.safetensors"), tensors, metadata={"format": "mlx"})
    for file in files:
        shutil.copyfile(file, directory / pathlib.Path(file).name)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
