"""The fixtures of the Swift runtime's contract tests (runtime/Tests/SolitonRuntimeTests/Fixtures/): each host op's
cases with the compiler's interpreter's reference outputs (`soliton.interp.lowered`, ADR-034), floats as their bit
patterns and files as their bytes (numbers only, so that no random text enters the repository); digests of the RoPE
tables and masks at every position a T = 8192 bundle reaches; pictures and what the host makes of them for an encoder,
whole for small ones and as digests for a screenshot's size; and a tree whose content hash the bundle writer
computed. `python tests/runtime/swift_fixtures.py` rewrites them; test_swift_fixtures.py checks that they are
current."""
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

from soliton import bundle as writer
from soliton.interp import lowered, pictures

FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "runtime" / "Tests" / "SolitonRuntimeTests" / "Fixtures"


def tensor(x, dtype):
    """A tensor as the fixtures hold it: its dtype, shape and values, fp16 and fp32 as bit patterns."""
    x = np.asarray(x)
    if dtype == "fp16":
        held = x.astype(np.float16)
        assert np.array_equal(held.astype(x.dtype), x, equal_nan=True) if x.dtype.kind == "f" else True
        bits = held.view(np.uint16)
    elif dtype == "fp32":
        bits = x.astype(np.float32).view(np.uint32)
    else:
        bits = x.astype(np.int32)
    return {"dtype": dtype, "shape": list(x.shape), "bits": [int(b) for b in bits.reshape(-1)]}


def case(op, args, attrs, outputs, arg_dtypes, out_dtypes):
    return {"op": op, "attrs": attrs, "args": [tensor(a, d) for a, d in zip(args, arg_dtypes, strict=True)],
            "outputs": [tensor(o, d) for o, d in zip(outputs, out_dtypes, strict=True)]}


def digest(arrays):
    """sha256 of fp16 arrays' bit patterns, in order."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a).astype(np.float16).view(np.uint16).astype("<u2").tobytes())
    return h.hexdigest()


def host_ops():
    cases = []
    for attrs in ({"dims": 16, "base": 1e7, "scale": 1.0, "chunk": 1, "dtype": "fp16"},
                  {"dims": 64, "base": 1e4, "scale": 0.5, "chunk": 64, "dtype": "fp16"},
                  {"dims": 32, "base": 1e6, "chunk": 8, "dtype": "fp32"},
                  {"dims": 64, "base": 10000000.0, "scale": 1.0, "chunk": 1, "dtype": "fp16"}):
        for offset in (0, 13, 8191):
            args = [np.array(offset, np.int32)]
            cases.append(case("host.rope_tables", args, attrs, lowered.rope_tables(args, attrs), ["int32"],
                              [attrs["dtype"]] * 2))
    positions = np.array([3, 0, 9, 8191], np.int32)                 # positions given, no chunk
    attrs = {"dims": 8, "base": 1e4, "dtype": "fp16"}
    cases.append(case("host.rope_tables", [positions], attrs, lowered.rope_tables([positions], attrs), ["int32"],
                      ["fp16"] * 2))
    for offset, chunk, length in ((0, 1, None), (5, 1, None), (0, 8, 8), (3, 8, 5), (16, 8, 0)):
        attrs = {"capacity": 32, "chunk": chunk, "pattern": "readonly_io", "dtype": "fp16"}
        args = [np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
        cases.append(case("host.make_mask", args, attrs, lowered.make_mask(args, attrs), ["int32"] * len(args),
                          ["fp16"]))
    attrs = {"dims": 8, "inverse_frequencies": [1.0, 0.03, 0.0, 0.0], "chunk": 4, "dtype": "fp16"}   # a part turns
    for offset in (0, 8190):
        args = [np.array(offset, np.int32)]
        cases.append(case("host.rope_tables", args, attrs, lowered.rope_tables(args, attrs), ["int32"], ["fp16"] * 2))
    for offset, chunk, length in WINDOWS:
        attrs = {"capacity": 6, "chunk": chunk, "pattern": "readonly_io", "dtype": "fp16", "window": 6}
        args = [np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
        cases.append(case("host.make_mask", args, attrs, lowered.make_mask(args, attrs), ["int32"] * len(args),
                          ["fp16"]))
    for capacity, window, offset in WRITTEN:
        attrs = {"capacity": capacity, "chunk": 1, "pattern": "state_blend", "dtype": "fp16",
                 **({} if window is None else {"window": window})}
        args = [np.array(offset, np.int32)]
        cases.append(case("host.make_mask", args, attrs, lowered.make_mask(args, attrs), ["int32"], ["fp16"]))
    cache = np.random.default_rng(5).standard_normal((1, 3, 1, 16)).astype(np.float16)
    for window, offset in ((6, 0), (6, 4), (6, 6), (6, 15), (16, 16), (1, 3)):
        args, attrs = [cache, np.array(offset, np.int32)], {"window": window}
        cases.append(case("host.kv_window", args, attrs, lowered.kv_window(args, attrs), ["fp16", "int32"], ["fp16"]))
    for window, offset in ((6, 0), (6, 4), (6, 5), (6, 15), (16, 15), (1, 3)):
        args, attrs = [cache, np.array(offset, np.int32)], {"window": window, "pattern": "state_blend"}
        cases.append(case("host.kv_window", args, attrs, lowered.kv_window(args, attrs), ["fp16", "int32"], ["fp16"]))
    for length in (0, 3, 8, 11):
        attrs, args = {"chunk": 8, "dtype": "fp16"}, [np.array([length], np.int32)]
        cases.append(case("host.row_mask", args, attrs, lowered.row_mask(args, attrs), ["int32"], ["fp16"]))
    for taps in (3, 4):
        for length in (-1, 0, 1, 5, 8, 9):
            attrs, args = {"window": 3, "chunk": 8, "taps": taps, "dtype": "fp16"}, [np.array([length], np.int32)]
            cases.append(case("host.conv_select", args, attrs, lowered.conv_select(args, attrs), ["int32"], ["fp16"]))
    attrs, args = {"window": 3, "chunk": 8, "dtype": "fp16"}, [np.array([5], np.int32)]           # taps = window
    cases.append(case("host.conv_select", args, attrs, lowered.conv_select(args, attrs), ["int32"], ["fp16"]))
    rng = np.random.default_rng(1)
    for new_dtype in ("fp16", "fp32"):
        for offset, length in ((0, None), (7, None), (2, 3), (2, 0)):
            cache = rng.standard_normal((1, 4, 1, 16)).astype(np.float16)
            new = rng.standard_normal((1, 4, 1, 5)).astype(np.float16 if new_dtype == "fp16" else np.float32)
            args = [cache, new, np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
            want = lowered.kv_store([np.array(cache, np.float32), *args[1:]], {})[0].astype(np.float16)
            cases.append(case("host.kv_store", args, {}, [want], ["fp16", new_dtype] + ["int32"] * (len(args) - 2),
                              ["fp16"]))
    drawn_apart = np.random.default_rng(6)
    caches = [drawn_apart.standard_normal((1, c, 1, 16)).astype(np.float16) for c in (3, 5, 2)]
    for offset, given in ((4, {}), (16, {}), (5, {"pattern": "state_blend"})):              # several caches at once
        args, attrs = [*caches, np.array(offset, np.int32)], {"window": 6, **given}
        cases.append(case("host.kv_window", args, attrs, lowered.kv_window(args, attrs), ["fp16"] * 3 + ["int32"],
                          ["fp16"]))
    for new_dtype, length in (("fp16", None), ("fp16", 3), ("fp32", 3)):
        new = drawn_apart.standard_normal((1, 10, 1, 5)).astype(np.float16 if new_dtype == "fp16" else np.float32)
        args, attrs = [*caches, new, np.array(2, np.int32)], {"caches": 3}
        args += [] if length is None else [np.array([length], np.int32)]
        want = lowered.kv_store([*(np.array(c, np.float32) for c in caches), *args[3:]], attrs)
        cases.append(case("host.kv_store", args, attrs, [w.astype(np.float16) for w in want],
                          ["fp16"] * 3 + [new_dtype] + ["int32"] * (len(args) - 4), ["fp16"] * 3))
    for shard_dtype in ("fp16", "fp32"):
        shards = [rng.standard_normal((1, n, 1, 3)).astype(np.float16 if shard_dtype == "fp16" else np.float32)
                  for n in (5, 7, 4)]
        merged = lowered.logits_merge(shards, {})
        cases.append(case("host.logits_merge", shards, {}, merged, [shard_dtype] * 3, ["fp32"]))
        cases.append(case("host.sample", merged, {}, lowered.sample(merged, {}), ["fp32"], ["int32"]))
    ties = np.array([[1.0, 3.0, 3.0, 2.0], [np.nan, 1.0, 5.0, np.nan], [-1.0, -1.0, -1.0, -1.0]], np.float32)
    cases.append(case("host.sample", [ties], {}, lowered.sample([ties], {}), ["fp32"], ["int32"]))
    return cases


WINDOWS = ((0, 1, None), (4, 1, None), (9, 1, None), (0, 8, 8), (3, 8, 5), (12, 8, 8))   # offset, chunk, real rows
WRITTEN = ((32, None, 0), (32, None, 13), (32, None, 31), (6, 6, 0), (6, 6, 4), (6, 6, 5), (6, 6, 30))  # T, W, offset
LOOKUPS = ({}, {"scale": 39.25}, {"columns": [64, 128]}, {"columns": [70, 90], "scale": 16.0}, {"scale": 0.1})
PLACEHOLDERS = [{"token": 3}, {"token": 39, "reads": 0}]     # a row the caller gives; another token's


def embedding_cases():
    """MLX-format 4-bit and fp16 tables as the bundle writer writes host/embedding, with ids and their rows: whole, a
    range of their columns (whole groups or not), and scaled."""
    rng = np.random.default_rng(3)
    out = []
    codes = rng.integers(0, 2**32, (96, 16), dtype=np.uint32)
    scales = (rng.standard_normal((96, 2)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    biases = (rng.standard_normal((96, 2)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    parts = {"t.weight": (codes, "U32"), "t.scales": (scales, "BF16"), "t.biases": (biases, "BF16")}
    fmt = {"kind": "affine", "bits": 4, "group_size": 64}
    ids = np.array([0, 5, 95, 5, 17], np.int32)
    as_f32 = [(np.asarray(a, np.uint32) << 16).view(np.float32) for a in (scales, biases)]
    for change in LOOKUPS:
        attrs = {"dtype": "fp16", **change}
        want = lowered.embedding_lookup([(codes, *as_f32), ids], {**fmt, **attrs})
        out.append({"parts": safetensors(parts), "described": {"parameter": "t.weight", "format": fmt,
                                                                "tensors": list(parts)},
                    "ids": [int(i) for i in ids], "attrs": attrs, "rows": tensor(want[0], "fp16")})
    table = rng.standard_normal((40, 24)).astype(np.float16)
    ids = np.array([39, 0, 7], np.int32)
    for attrs in ({"dtype": "fp16"}, {"dtype": "fp16", "columns": [5, 12], "scale": 39.25}):
        want = lowered.embedding_lookup([table, ids], attrs)
        out.append({"parts": safetensors({"e.weight": (table, "F16")}),
                    "described": {"parameter": "e.weight", "format": {"kind": "fp16"}, "tensors": ["e.weight"]},
                    "ids": [int(i) for i in ids], "attrs": attrs, "rows": tensor(want[0], "fp16")})
    ids, attrs = np.array([7, 3, 39, 3, 3], np.int32), {"dtype": "fp16", "scale": 2.0, "placeholders": PLACEHOLDERS}
    for given in ([], [rng.standard_normal((2, 24)).astype(np.float32)]):      # the last 3 is a chunk's padding
        out.append({**out[-1], "ids": [int(i) for i in ids], "attrs": attrs,
                    **({"given": tensor(given[0], "fp32")} if given else {}),
                    "rows": tensor(lowered.embedding_lookup([table, ids, *given], attrs)[0], "fp16")})
    return out


def cluster_cases():
    """`host.cluster_sample` over an MLX-format 4-bit table and an fp16 one with their clusters' token ids beside them,
    as the bundle writer writes host/<name>_clusters: 8 clusters of 12 tokens. Among the cases: equal clusters, the
    best one's token of a row that a worse one's has too, and a row of zeros, for which every token's score is equal."""
    rng, out, attrs = np.random.default_rng(9), [], {"clusters": 8, "top": 3}
    codes = rng.integers(0, 2**32, (96, 16), dtype=np.uint32)
    scales, biases = ((rng.standard_normal((96, 2)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
                      for _ in range(2))
    ordering = rng.permutation(96).astype(np.int32)
    codes[ordering[:24]], scales[ordering[:24]], biases[ordering[:24]] = (a[ordering[0]] for a in (codes, scales,
                                                                                                   biases))
    wide = [(np.asarray(a, np.uint32) << 16).view(np.float32) for a in (scales, biases)]
    q = codes[:, :, None] >> (4 * np.arange(8, dtype=np.uint32)) & 15
    rows = q.reshape(96, 2, 64).astype(np.float32) * wide[0][..., None] + wide[1][..., None]
    table = rng.standard_normal((96, 24)).astype(np.float16)
    for parts, fmt, held in (
            ({"t.weight": (codes, "U32"), "t.scales": (scales, "BF16"), "t.biases": (biases, "BF16")},
             {"kind": "affine", "bits": 4, "group_size": 64}, rows.reshape(96, 128)),
            ({"t.weight": (table, "F16")}, {"kind": "fp16"}, table)):
        described = {"parameter": "t.weight", "format": fmt, "tensors": list(parts), "beside": ["ordering"]}
        picked = []
        for i in range(6):
            scores = np.round(rng.standard_normal((1, 8, 1, 1)) * 2).astype(np.float16)     # whole numbers: some equal
            if i == 0:
                scores[0, :2] = 9                                           # the clusters whose tokens' rows are equal
            row = (rng.standard_normal((1, held.shape[1], 1, 1)) * (i > 1)).astype(np.float16)
            want = lowered.cluster_sample([scores, row, held, ordering], attrs)
            picked.append({"args": [tensor(scores, "fp16"), tensor(row, "fp16")], "token": int(want[0][0])})
        out.append({"parts": safetensors({**parts, "ordering": (ordering, "I32")}), "described": described,
                    "attrs": attrs, "picked": picked})
    return out


def safetensors(parts):
    header, data, offset = {}, b"", 0
    for name, (a, dtype) in parts.items():
        raw = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        data, offset = data + raw, offset + len(raw)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    return list(struct.pack("<Q", len(encoded)) + encoded + data)


def digests():
    """Every decode position's RoPE tables and mask, and every prefill chunk's, of a T = 8192 bundle with the 27B's
    attributes: the digest of their fp16 bit patterns in position order."""
    rope1 = {"dims": 64, "base": 10000000.0, "scale": 1.0, "chunk": 1, "dtype": "fp16"}
    rope64 = {**rope1, "chunk": 64}
    out = {"rope_decode": {"attrs": rope1, "offsets": [0, 8192, 1],
                           "sha256": digest(t for p in range(8192) for t in lowered.rope_tables([np.array(p)], rope1))},
           "rope_prefill": {"attrs": rope64, "offsets": [0, 8192, 64],
                            "sha256": digest(t for p in range(0, 8192, 64)
                                             for t in lowered.rope_tables([np.array(p)], rope64))}}
    mask1 = {"capacity": 8192, "chunk": 1, "pattern": "readonly_io", "dtype": "fp16"}
    positions = [0, 1, 2, 63, 64, 4095, 8190, 8191]
    out["mask_decode"] = {"attrs": mask1, "positions": positions,
                          "sha256": digest(lowered.make_mask([np.array(p)], mask1)[0] for p in positions)}
    mask64 = {**mask1, "chunk": 64}
    chunks = [(0, 64), (64, 1), (128, 17), (8128, 64)]
    out["mask_prefill"] = {"attrs": mask64, "chunks": [list(c) for c in chunks],
                           "sha256": digest(lowered.make_mask([np.array(p), np.array([n])], mask64)[0]
                                            for p, n in chunks)}
    return out


PICTURES = ((30, 40), (12, 24), (9, 200), (131, 17), (64, 64))        # sizes: one kept, one narrower than a cell, …
SMALL = {"patch": 4, "cell": 3, "patches": 27, "dims": 8, "base": 100.0, "dtype": "fp16"}
LARGE = {"patch": 16, "cell": 3, "patches": 2520, "dims": 64, "base": 100.0, "dtype": "fp16"}


def drawn(height, width):
    """A picture (H, W, 3) both sides draw by the same rule: stripes, slopes and edges in each channel."""
    y, x, c = np.mgrid[:height, :width, :3]
    return (((x * x * 3 + y * 5 + x * y * c) >> 2) & 255).astype(np.uint8)


def positions(attrs, width):
    """Learned positions (2, P, D) both sides make by the same rule, for the longest side `attrs` allows."""
    longest = attrs["patches"] // attrs["cell"]
    return ((np.arange(2 * longest * width) * 37 % 1021 - 510) / 256).reshape(2, longest, width).astype(np.float16)


def picture_cases():
    """`host.image_patches` of small pictures, whole, and of a screenshot's sizes as digests."""
    table, out = positions(SMALL, 8), {"small": [], "large": []}
    for size in PICTURES:
        made = pictures.image_patches([table, drawn(*size)], SMALL)
        out["small"].append({"size": list(size), "attrs": SMALL, "outputs": [tensor(o, "fp16") for o in made]})
    table = positions(LARGE, 96)
    for size in ((800, 1280), (1080, 1920), (700, 520), (672, 960)):
        out["large"].append({"size": list(size), "attrs": LARGE, "width": 96, "digests": [
            digest([o]) for o in pictures.image_patches([table, drawn(*size)], LARGE)]})
    return out


def content_hash(tmp):
    """A small tree, with names that sort differently by path component than by string and a manifest that holds
    floats, nested objects and non-ASCII text, and the content hash the bundle writer gives it."""
    files = {"manifest.json": json.dumps({"format": "soliton-bundle", "content_hash": "sha256:" + "1" * 64,
                                          "x": 1e-06, "y": 10000000.0, "z": [1, 2.5, -0.0, 1e+16, 123456789012],
                                          "name": "naïve ☃ \U0001d11e \"q\" \\ \n\t\u007f",
                                          "nested": {"b": 1, "a": [True, False, None], "é": {}, "B": []}},
                                         indent=2).encode(),
             "a/b": b"\0\1\2", "a.b": b"dot", "a-b/c": b"dash", "a/.DS_Store": b"\0", "a/.hidden": b"h",
             "reports/bench/r.json": b"{}", "reports/verification.json": b"{}", "reports/residency.json": b"[]"}
    for rel, data in files.items():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_bytes(data)
    return {"files": {rel: list(data) for rel, data in files.items()},
            "sha256": writer.content_hash(tmp)}


def floats():
    """Floats as Python's `repr` writes them (the content hash dumps the manifest's floats so): around the switches to
    exponent notation (1e16 and 1e-4), 2^53, the extremes, and seeded values across every magnitude, each with its
    bit pattern."""
    values = [0.1, 1 / 3, 2 / 3, 1.5, 100.0, 123456789.0, 1e7, 9.5e15, 1e16, 9999999999999998.0, 1e17, 1e22, 1e23,
              2.0**53, 2.0**53 + 2, 2.0**60, 1e-4, 9.99e-5, 1e-5, 1.5e-7, 5e-324, 2.2250738585072014e-308,
              1.7976931348623157e308, 256.0, 0.95, 1e-06, 123.456, 4.35]
    for v in (1e16, 1e-4):
        values += [float(np.nextafter(v, 0)), float(np.nextafter(v, np.inf))]
    rng = np.random.default_rng(11)
    values += [float(m * 10.0 ** e) for m, e in zip(rng.uniform(1, 10, 120), rng.integers(-30, 30, 120), strict=True)]
    values += [-v for v in values[:12]]
    return [{"bits": str(struct.unpack("<Q", struct.pack("<d", v))[0]), "repr": repr(v)} for v in values]


def fixtures(tmp):
    return {"host_ops.json": {"cases": host_ops(), "embedding": embedding_cases(), "clusters": cluster_cases(),
                              "digests": digests()},
            "pictures.json": picture_cases(), "content_hash.json": content_hash(tmp), "floats.json": floats()}


def text(value):
    return json.dumps(value, indent=None, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for name, value in fixtures(pathlib.Path(tmp)).items():
            (FIXTURES / name).write_text(text(value))
            print(f"wrote {FIXTURES / name}")
    sys.exit(0)
