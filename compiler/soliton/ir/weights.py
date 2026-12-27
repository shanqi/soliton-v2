"""The weight store (04-tracing.md, 08-weights.md): a checkpoint's tensors by parameter path, memory-mapped from its
safetensors files, with the quantization settings of its `config.json` (mlx-lm's "quantization": defaults plus
per-module overrides). An MLX affine weight is one entry, its packed codes `<module>.weight` with `<module>.scales`
and `<module>.biases`; a WeightRef names the entry with its source format and a content hash of its bytes. A path may
name a range of a parameter's rows, `<path>[lo:hi]`: an entry of its own, holding those rows alone (one block's part of
a projection that computes something for every block, say)."""
import hashlib
import json
import pathlib
import re
import struct

import numpy as np

from .module import WeightRef

DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64,
          "I32": np.int32, "I16": np.int16, "I8": np.int8, "U32": np.uint32, "U16": np.uint16, "U8": np.uint8,
          "BOOL": np.bool_}
FORMATS = {"F32": "fp32", "F16": "fp16", "BF16": "bf16"}
AFFINE = (".scales", ".biases")
CHUNK = 1 << 24
ROWS = re.compile(r"(?P<path>.+)\[(?P<lo>\d+):(?P<hi>\d+)\]")


class WeightError(KeyError):
    """A parameter the checkpoint does not hold, or holds in a form the store does not read."""


def row_range(path):
    """A parameter path as (the parameter's own path, (lo, hi)) when it names a range of rows, else (path, None)."""
    m = ROWS.fullmatch(path)
    return (m["path"], (int(m["lo"]), int(m["hi"]))) if m else (path, None)


def _tensors(path):
    """The safetensors header of one file: {name: (dtype, shape, start, end)} with absolute byte offsets; ValueError
    when the file is not safetensors (truncated, say)."""
    size = path.stat().st_size
    try:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if 8 + n > size:
                raise ValueError(f"a header of {n} bytes in a file of {size}")
            header = json.loads(f.read(n))
        found = {name: (t["dtype"], tuple(t["shape"]), 8 + n + t["data_offsets"][0], 8 + n + t["data_offsets"][1])
                 for name, t in header.items() if name != "__metadata__"}
    except (struct.error, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{path}: not a safetensors file ({e})") from None
    if any(end > size for *_, end in found.values()):
        raise ValueError(f"{path}: not a safetensors file (tensor data past its end, {size} bytes)")
    return found


def bf16_to_fp32(raw):
    """bfloat16 bit patterns (uint16) as float32: the high half of each float32."""
    return (np.asarray(raw, np.uint32) << 16).view(np.float32)


def _settings(quantization):
    """(defaults, {module path: settings, or False for a module stored unquantized}) from config.json's form (defaults
    with per-module entries beside them) or the author stage's (defaults with an `overrides` map)."""
    defaults = {k: quantization[k] for k in ("mode", "bits", "group_size") if k in quantization}
    if "overrides" in quantization:
        return defaults, dict(quantization["overrides"])
    return defaults, {k: v for k, v in quantization.items() if k not in ("mode", "bits", "group_size")}


class WeightStore:
    """`quantization` is what mlx-lm's loader applies, as the author stage records it (ModelSpec.quantization), when
    the checkpoint's layers differ from config.json's settings; without it, config.json's settings stand.
    `components` maps a parameter-path prefix (`mtp.`) to the store of a component authored from a checkpoint of its
    own: this store holds that store's tensors under the prefix, each in its own quantization settings."""

    def __init__(self, directory, quantization=None, components=None):
        self.directory = pathlib.Path(directory)
        config = json.loads((self.directory / "config.json").read_text())
        self.quantization = (quantization if quantization is not None else
                             config.get("quantization") or config.get("quantization_config") or {})
        self.tensors = {}
        for path in sorted(self.directory.glob("*.safetensors")):
            self.tensors.update({name: (path, *t) for name, t in _tensors(path).items()})
        self.components = dict(components or {})
        for prefix, store in self.components.items():
            clash = sorted(n for n in self.tensors if n.startswith(prefix))
            if clash:
                raise ValueError(f"{self.directory} holds {clash[0]}, a name under component prefix {prefix}")
            self.tensors.update({prefix + name: entry for name, entry in store.tensors.items()})

    def _component(self, path):
        """(prefix, store) of the component whose tensors `path` names, or (None, None) for this checkpoint's."""
        return next(((p, s) for p, s in self.components.items() if path.startswith(p)), (None, None))

    def component(self, path):
        """The prefix of the component checkpoint that holds parameter `path`, or None for this checkpoint's."""
        return self._component(path)[0]

    def paths(self):
        """Every parameter path: tensor names, with an affine weight's scales and biases folded into its entry."""
        return sorted(n for n in self.tensors if not (n.endswith(AFFINE) and self._affine_base(n) in self.tensors))

    @staticmethod
    def _affine_base(name):
        return name.rsplit(".", 1)[0] + ".weight"

    def extent(self, name, rows):
        """(file, dtype, shape, start, end) of a stored tensor, or of its `rows` [lo, hi) alone; WeightError for rows
        the tensor does not have."""
        file, dtype, shape, start, end = self.tensors[name]
        if rows is None:
            return file, dtype, shape, start, end
        lo, hi = rows
        if not shape or not 0 <= lo < hi <= shape[0]:
            raise WeightError(f"rows [{lo}, {hi}) of {name}, which has shape {list(shape)}")
        row = (end - start) // shape[0]
        return file, dtype, (hi - lo, *shape[1:]), start + lo * row, start + hi * row

    def parts(self, path):
        """The stored tensors of a parameter path's entry, as [(name, extent())]: the tensor, or an affine weight's
        codes, scales and biases, each at the path's rows."""
        path, rows = row_range(path)
        return [(name, self.extent(name, rows)) for name in self._parts(path)]

    def _parts(self, path):
        prefix, store = self._component(path)
        if store is not None:
            return [prefix + name for name in store._parts(path.removeprefix(prefix))]
        if path not in self.tensors:
            raise WeightError(f"the checkpoint has no parameter {path}")
        module = path.removesuffix(".weight")
        if path.endswith(".weight") and f"{module}.scales" in self.tensors:
            return [path, f"{module}.scales"] + ([f"{module}.biases"] if f"{module}.biases" in self.tensors else [])
        return [path]

    def source_format(self, path):
        """{"kind": "fp32" | "fp16" | "bf16"}, or {"kind": "affine", "bits", "group_size"} from the quantization
        settings (a module's own entry overrides the defaults); a component's parameter in that component's."""
        path, _ = row_range(path)
        prefix, store = self._component(path)
        if store is not None:
            return store.source_format(path.removeprefix(prefix))
        parts = self._parts(path)
        if len(parts) > 1:
            defaults, modules = _settings(self.quantization)
            q = modules.get(path.removesuffix(".weight"), defaults)
            if q is False:
                raise WeightError(f"{path}: stored with scales, but its settings say it is not quantized")
            q = {**defaults, **q}
            if q.get("mode", "affine") != "affine" or len(parts) != 3:
                raise WeightError(f"{path}: quantization mode {q.get('mode')!r} is not MLX affine")
            return {"kind": "affine", "bits": q["bits"], "group_size": q["group_size"]}
        dtype = self.tensors[path][1]
        if dtype not in FORMATS:
            raise WeightError(f"{path}: dtype {dtype} is not a weight format")
        return {"kind": FORMATS[dtype]}

    def raw(self, name, rows=None):
        """A tensor as stored, or its `rows` [lo, hi), memory-mapped (bfloat16 as its uint16 bit patterns)."""
        file, dtype, shape, start, end = self.extent(name, rows)
        if start == end:
            return np.zeros(shape, DTYPES[dtype])
        return np.memmap(file, DTYPES[dtype], "r", offset=start, shape=shape)

    def content_hash(self, path):
        """sha256 over the entry's stored bytes: the tensor, or the codes, scales and biases in that order."""
        h = hashlib.sha256()
        for _, (file, _, _, start, end) in self.parts(path):
            with open(file, "rb") as f:
                f.seek(start)
                for at in range(start, end, CHUNK):
                    h.update(f.read(min(CHUNK, end - at)))
        return "sha256:" + h.hexdigest()

    def ref(self, path, id):
        """The WeightRef of a parameter; its shape is the stored one (packed codes for an affine weight)."""
        return WeightRef(id, path, self.parts(path)[0][1][2], self.source_format(path), None, self.content_hash(path))

    def _float(self, name, rows=None):
        raw = self.raw(name, rows)
        return bf16_to_fp32(raw) if self.tensors[name][1] == "BF16" else np.array(raw, np.float32)

    def load(self, path):
        """A parameter as the interpreter takes it: float32, or (codes, scales, biases) for an affine weight. The arrays
        own their memory: a memory map left alive would hold a file descriptor open, and a process that binds weights
        many times would run out of them."""
        base, rows = row_range(path)
        parts = self._parts(base)
        if len(parts) > 1:
            return (np.array(self.raw(parts[0], rows)), *(self._float(name, rows) for name in parts[1:]))
        return self._float(base, rows)

    def bind(self, module):
        """The data of every weight a module references, keyed by weight id, for the interpreter."""
        return {w.id: self.load(w.path) for w in module.weights}
