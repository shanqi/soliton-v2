"""A bundle's picture encoder on coremltools: its component of kind `encoder`, whose programs begin with
`host.image_patches`, model-agnostic, for parity runs beside the prototype's sessions (prototype.py).

`PictureEncoder.encode` takes a picture (H, W, 3) of 8-bit red, green and blue and gives its rows (n, D), one a pooling
cell, which `Session.prefill` takes in place of the prompt's placeholder tokens' own. The host op is computed as the
compiler's interpreter computes it (soliton.interp.pictures, against which it is tested): the picture resized to whole
cells with a bicubic filter in fixed point, its patches cell by cell with the padding last, their learned positions,
their rotary tables, and the mask that hides the padding. The functions load on the units that the component's compute
policy asks for."""
import math
import pathlib

import coremltools as ct
import numpy as np

from .bundle import Bundle, BundleError
from .prototype import MASKED, EmbeddingTable, _float, cast

OP = "host.image_patches"
BITS = 22                                       # the fixed point of the resize filter's weights
POLICIES = {"ne": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY}


def grid(height, width, attrs):
    """The (rows, columns) of patches a picture is resized to: its proportions kept, each side whole cells, rounded
    down, at most `patches` in all; a picture too narrow for one cell takes one."""
    patch, cell, patches = attrs["patch"], attrs["cell"], attrs["patches"]
    side, most = patch * cell, patches // cell ** 2
    if height < 1 or width < 1:
        raise ValueError(f"a picture of {width} x {height} pixels")
    factor = math.sqrt(patches * patch ** 2 / (height * width))
    h, w = math.floor(factor * height / side), math.floor(factor * width / side)
    if not h and not w:
        raise ValueError(f"a picture of {width} x {height} pixels does not make a cell of {side} pixels")
    if not h:
        w, h = min(width // height, most), 1
    elif not w:
        h, w = min(height // width, most), 1
    return h * cell, w * cell


def _kernel(x):
    x = np.abs(x)
    near = ((-0.5 + 2.0) * x - (-0.5 + 3.0)) * x * x + 1
    return np.where(x < 1, near, np.where(x < 2, (((x - 5) * x + 8) * x - 4) * -0.5, 0.0))


def _along(image, target):
    """`image` (S, …) resized along its first axis, each value rounded and clipped to 8 bits."""
    source = len(image)
    if source == target:
        return image
    scale = source / target
    spread, out = max(scale, 1.0), np.empty((target, *image.shape[1:]), np.uint8)
    for i in range(target):
        center = (i + 0.5) * scale
        first, last = max(int(center - 2 * spread + 0.5), 0), min(int(center + 2 * spread + 0.5), source)
        k = _kernel((np.arange(first, last) - center + 0.5) * (1.0 / spread))
        total = 0.0
        for v in k:                             # summed in order, as the reference sums it
            total += v
        k = k / total if total else k
        fixed = np.trunc(k * (1 << BITS) + np.where(k >= 0, 0.5, -0.5)).astype(np.int64)
        summed = np.tensordot(fixed, image[first:last].astype(np.int64), axes=1) + (1 << (BITS - 1))
        out[i] = np.clip(summed >> BITS, 0, 255)
    return out


def resized(image, height, width):
    """`image` (H, W, 3) uint8 at (height, width): along its rows first, then its columns."""
    return _along(_along(image.transpose(1, 0, 2), width).transpose(1, 0, 2), height)


def image_patches(table, picture, attrs):
    """The op's five outputs from the learned positions (2, P, D) and a picture (H, W, 3), uint8: the patches, their
    position rows, cos, sin and the mask."""
    patch, cell, n, dims = (attrs[k] for k in ("patch", "cell", "patches", "dims"))
    dtype = attrs.get("dtype", "fp16")
    high, wide = grid(*picture.shape[:2], attrs)
    real = high * wide
    pixels = resized(picture, high * patch, wide * patch)
    # each axis cut into cells and patches; the cells' axes first, then the patches', then the pixels'
    cells = (high // cell, cell, wide // cell, cell)
    order = pixels.reshape(high // cell, cell, patch, wide // cell, cell, patch, 3).transpose(0, 3, 1, 4, 2, 5, 6)
    at = np.arange(real).reshape(cells).transpose(0, 2, 1, 3).reshape(-1)
    y, x = np.divmod(at, wide)

    def padded(rows):
        out = np.zeros((1, rows.shape[1], 1, n), np.float32)
        out[0, :, 0, :real] = rows.T
        return cast(out, dtype)
    values = 2 * (order.reshape(real, -1).astype(np.float32) * np.float32(1 / 255) - np.float32(0.5))
    powers = attrs["base"] ** (-np.arange(0, dims // 2, 2) / (dims // 2))
    angles = np.concatenate([np.tile(p[:, None].astype(np.float64) * powers, 2) for p in (x, y)], axis=1)
    mask = np.full((1, 1, 1, n), MASKED, np.float32)
    mask[..., :real] = 0
    return [padded(values), padded(np.asarray(table[0], np.float32)[x] + np.asarray(table[1], np.float32)[y]),
            *(padded(f(angles)).transpose(0, 2, 1, 3) for f in (np.cos, np.sin)), cast(mask, dtype)]


class PictureEncoder:
    """The picture encoder of the bundle at `path`: its component `component`, or the first of kind `encoder` whose
    programs begin with a picture, on `units` ("policy", what its compute policy asks for, or "cpu_only"). Of several
    programs it runs the one of the most patches."""

    def __init__(self, path, units="policy", component=None):
        self.bundle = Bundle(path)
        found = [c for c in self.bundle.manifest["components"] if c.get("kind") == "encoder" and component in (
            None, c["name"]) and any(steps[0]["op"] == OP for steps in c["step_programs"].values())]
        if not found:
            raise BundleError(f"{path}: no picture encoder" + (f" named {component}" if component else ""))
        self.component = found[0]
        steps = max((s for s in self.component["step_programs"].values() if s[0]["op"] == OP),
                    key=lambda s: s[0]["attrs"]["patches"])
        self.host, self.calls = steps[0], steps[1:]
        if any(s["op"] != "predict" or s.get("repeat", 1) != 1 for s in self.calls) or not self.calls:
            raise BundleError(f"{path}: an encoder's program is a picture's patches, then its functions' calls")
        table = EmbeddingTable(self.bundle.inside(self.host["table"], "a picture's positions"))
        name = table.names[0]
        self.table, attrs = _float(table.tensors[name], table.dtypes[name]), self.host["attrs"]
        if self.table.ndim != 3 or len(self.table) != 2 or self.table.shape[1] < attrs["patches"] // attrs["cell"]:
            raise BundleError(f"{path}: positions {self.table.shape}, not (2, P, D) for up to {attrs['patches']} "
                              "patches")
        policy = self.component.get("compute_policy", "ne")
        self.units, self.models = POLICIES["cpu" if units == "cpu_only" else policy], {}
        self.functions = {f"{pathlib.PurePosixPath(f['package']).stem}.{f['name']}": f
                          for f in self.component["functions"]}

    def model(self, key):
        """The function `package.name`, loaded from the package's compiled form beside it and kept."""
        if key not in self.models:
            f = self.functions[key]
            package = pathlib.PurePosixPath(f["package"])
            compiled = self.bundle.inside((package.parent / "compiled" / f"{package.stem}.mlmodelc").as_posix(),
                                          f"function {key}")
            self.models[key] = ct.models.CompiledMLModel(str(compiled), self.units, function_name=f["name"])
        return self.models[key]

    def rows(self, height, width):
        """The rows a picture of `height` by `width` pixels gives."""
        high, wide = grid(height, width, self.host["attrs"])
        return high * wide // self.host["attrs"]["cell"] ** 2

    def encode(self, picture):
        """The rows (n, D), float32, of a picture (H, W, 3) of 8-bit red, green and blue."""
        picture = np.asarray(picture)
        if picture.ndim != 3 or picture.shape[2] != 3 or picture.dtype != np.uint8:
            raise ValueError(f"a picture (H, W, 3) of uint8, not {picture.shape} of {picture.dtype}")
        made = image_patches(self.table, picture, self.host["attrs"])
        bindings, last = dict(zip(self.host["out"], made, strict=True)), None
        for step in self.calls:
            out = self.model(step["function"]).predict({p: bindings[b].astype(np.float16)
                                                        for p, b in step["in"].items()})
            for port, last in step["out"].items():
                bindings[last] = out[port]
        return np.asarray(bindings[last], np.float32)[0, :, 0, :self.rows(*picture.shape[:2])].T
