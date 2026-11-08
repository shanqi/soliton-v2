"""The prototype runtime's host ops against the compiler's interpreter (ADR-034: the runtime implements each host op
as the interpreter does), and the bundle reader's refusals (its field tables the schema's) and content hash."""
import json
import pathlib
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from soliton.interp import lowered
from soliton_runtime import bundle, prototype


class FakeSession:
    def __init__(self, table=None):
        self.runtime = type("R", (), {"table": table})()
        self.sampler = prototype.greedy


def same(runtime_out, reference_out):
    assert len(runtime_out) == len(reference_out)
    for a, b in zip(runtime_out, reference_out, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("attrs", [{"dims": 16, "base": 1e7, "scale": 1.0, "chunk": 1, "dtype": "fp16"},
                                   {"dims": 64, "base": 1e4, "scale": 0.5, "chunk": 64, "dtype": "fp16"},
                                   {"dims": 32, "base": 1e6, "chunk": 8, "dtype": "fp32"}])
@pytest.mark.parametrize("offset", [0, 13, 8191])
def test_rope_tables(attrs, offset):
    args = [np.array(offset, np.int32)]
    same(prototype.rope_tables(FakeSession(), args, attrs), lowered.rope_tables(args, attrs))


@pytest.mark.parametrize("offset, chunk, length", [(0, 1, None), (5, 1, None), (0, 8, 8), (3, 8, 5), (16, 8, 0)])
def test_make_mask(offset, chunk, length):
    attrs = {"capacity": 32, "chunk": chunk, "pattern": "readonly_io", "dtype": "fp16"}
    args = [np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
    same(prototype.make_mask(FakeSession(), args, attrs), lowered.make_mask(args, attrs))


@pytest.mark.parametrize("length", [0, 3, 8, 11])
def test_row_mask(length):
    attrs, args = {"chunk": 8, "dtype": "fp16"}, [np.array([length], np.int32)]
    same(prototype.row_mask(FakeSession(), args, attrs), lowered.row_mask(args, attrs))


@pytest.mark.parametrize("taps", [3, 4])
@pytest.mark.parametrize("length", [-1, 0, 1, 5, 8, 9])
def test_conv_select(taps, length):
    attrs, args = {"window": 3, "chunk": 8, "taps": taps, "dtype": "fp16"}, [np.array([length], np.int32)]
    same(prototype.conv_select(FakeSession(), args, attrs), lowered.conv_select(args, attrs))


@pytest.mark.parametrize("offset, length", [(0, None), (7, None), (2, 3), (2, 0)])
def test_kv_store(offset, length):
    rng = np.random.default_rng(1)
    cache = rng.standard_normal((1, 4, 1, 16)).astype(np.float16)
    new = rng.standard_normal((1, 4, 1, 5)).astype(np.float32)
    args = [cache, new, np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
    want = lowered.kv_store([np.array(cache, np.float32), *args[1:]], {})
    got = prototype.kv_store(FakeSession(), [cache.copy(), *args[1:]], {})
    np.testing.assert_array_equal(np.asarray(got[0], np.float32), want[0].astype(np.float16).astype(np.float32))


def test_logits_merge_and_greedy_sample():
    rng = np.random.default_rng(2)
    shards = [rng.standard_normal((1, n, 1, 3)).astype(np.float32) for n in (5, 7, 4)]
    merged = prototype.logits_merge(FakeSession(), shards, {})
    same(merged, lowered.logits_merge(shards, {}))
    same(prototype.sample(FakeSession(), merged, {}), lowered.sample(merged, {}))


def test_embedding_lookup_dequantizes_the_tables_rows(tmp_path):
    """An MLX 4-bit table written as the bundle writer writes host/embedding: rows equal the interpreter's lookup."""
    mx.random.seed(3)
    table = nn.Embedding(96, 128)
    table.set_dtype(mx.bfloat16)
    q = nn.QuantizedEmbedding.from_embedding(table, group_size=64, bits=4)
    parts = {"t.weight": (q.weight, "U32"), "t.scales": (q.scales, "BF16"), "t.biases": (q.biases, "BF16")}
    header, data, offset = {}, b"", 0
    for name, (a, dtype) in parts.items():
        raw = np.asarray(a.view(mx.uint16) if dtype == "BF16" else a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        data, offset = data + raw, offset + len(raw)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (tmp_path / "embedding.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    fmt = {"kind": "affine", "bits": 4, "group_size": 64}
    (tmp_path / "embedding.json").write_text(json.dumps({"parameter": "t.weight", "format": fmt,
                                                         "tensors": list(parts)}))
    ids = np.array([0, 5, 95, 5, 17], np.int32)
    attrs = {"shape": [1, 128, 1, 5], "layout": "bc1s", "dtype": "fp16"}
    got = prototype.embedding_lookup(FakeSession(prototype.EmbeddingTable(tmp_path)), [ids], attrs)
    stored = tuple(np.asarray(a.view(mx.uint16) if k != "t.weight" else a) for k, a in
                   {k: v for k, (v, _) in parts.items()}.items())
    stored = (stored[0], (np.asarray(stored[1], np.uint32) << 16).view(np.float32),
              (np.asarray(stored[2], np.uint32) << 16).view(np.float32))
    want = lowered.embedding_lookup([stored, ids], {**fmt, "dtype": "fp16"})
    same(got, want)
    np.testing.assert_allclose(got[0][0, :, 0, :].T, np.asarray(q(mx.array(ids)).astype(mx.float32)), atol=1e-2)


def manifest(**change):
    m = {"format": "soliton-bundle", "format_version": 1, "backend": {"kind": "coreml", "min_os": {"macOS": "27.0.1"}},
         "components": [{"name": "text", "states": [{"kind": "kv"}], "step_programs": {"decode": [{"op": "predict"}]}}],
         "pipelines": [{"name": "chat", "driver": "autoregressive"}]}
    return {**m, **change}


@pytest.mark.parametrize("change, message", [
    ({"format_version": 2}, "format soliton-bundle 2"),
    ({"components": [{"name": "text", "states": [{"kind": "lru"}], "step_programs": {}}]}, "unknown state kind lru"),
    ({"components": [{"name": "text", "states": [], "step_programs": {"d": [{"op": "host.gather"}]}}]},
     "unknown op host.gather"),
    ({"pipelines": [{"name": "chat", "driver": "lookahead"}]}, "unknown driver lookahead"),
    ({"backend": {"kind": "coreml", "min_os": {"macOS": "99.0"}}}, "needs macOS 99.0"),
    ({"components": [{"name": "text", "states": [{"kind": "kv", "window": 4}], "step_programs": {}}]},
     "a kv state has unknown fields window"),
    ({"components": [{"name": "text", "states": [], "step_programs": {"d": [{"op": "predict", "cache": 1}]}}]},
     "a predict step with unknown fields cache"),
    ({"components": [{"name": "text", "states": [], "step_programs": {"d": [{"op": "host.sample", "seed": 1}]}}]},
     "a host.sample step with unknown fields seed"),
    ({"pipelines": [{"name": "chat", "driver": "autoregressive", "speed": 2}]}, "pipeline chat: unknown fields speed"),
    ({"pipelines": [{"name": "chat", "driver": "autoregressive", "host": {"embedding": "e", "lm_head": "h"}}]},
     "pipeline chat host: unknown fields lm_head"),
    ({"pipelines": [{"name": "chat", "driver": "autoregressive", "host": {"rope": {"partial_dims": 4, "yarn": 1}}}]},
     "pipeline chat host rope: unknown fields yarn"),
])
def test_the_reader_refuses_what_it_does_not_know(change, message):
    assert bundle.refusals(manifest(), os_version="27.2") == []
    assert any(message in p for p in bundle.refusals(manifest(**change), os_version="27.2"))


def test_the_reader_takes_abi_2s_speculative_driver():
    """ABI 2's driver: a pipeline that names a target component and its drafter (ADR-048)."""
    pipelines = [{"name": "chat", "driver": "autoregressive"},
                 {"name": "speculative", "driver": "speculative", "components": ["text", "mtp"]}]
    assert bundle.refusals(manifest(pipelines=pipelines), os_version="27.2") == []
    assert bundle.DRIVERS == {"autoregressive", "speculative"}


def test_the_readers_field_tables_are_the_schemas():
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" /
                         "soliton-bundle.v1.schema.json").read_text())
    defs = schema["$defs"]
    ops = {c["if"]["properties"]["op"].get("const"): c["then"]["$ref"].rsplit("/", 1)[1] for c in defs["step"]["allOf"]}
    io = next(c for c in defs["step"]["allOf"] if "enum" in c["if"]["properties"]["op"])
    for op in io["if"]["properties"]["op"]["enum"]:
        ops[op] = io["then"]["$ref"].rsplit("/", 1)[1]
    del ops[None]
    assert set(ops) == bundle.STEP_OPS == set(defs["step"]["properties"]["op"]["enum"])
    for op, ref in ops.items():
        assert bundle.STEP_FIELDS[op] == set(defs[ref]["properties"]), op
    for kind in bundle.STATE_KINDS:
        assert bundle.STATE_FIELDS[kind] == set(defs[f"{kind}_state"]["properties"]), kind
    assert bundle.STATE_KINDS == set(defs["state_kind"]["enum"])
    assert bundle.PIPELINE_FIELDS == set(defs["pipeline"]["properties"])
    host = defs["pipeline"]["properties"]["host"]
    assert bundle.HOST_FIELDS == set(host["properties"]) and bundle.ROPE_FIELDS == set(host["properties"]["rope"][
        "properties"])


def test_the_reader_hashes_as_the_writer_does(tmp_path):
    from soliton import bundle as writer

    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.bin").write_bytes(b"\0\1\2")
    (tmp_path / "a" / ".DS_Store").write_bytes(b"\0")
    (tmp_path / "reports" / "bench").mkdir(parents=True)
    (tmp_path / "reports" / "bench" / "r.json").write_text("{}")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "soliton-bundle", "content_hash": "sha256:" +
                                                        "1" * 64}))
    assert bundle.content_hash(tmp_path) == writer.content_hash(tmp_path)
    assert pathlib.Path(tmp_path / "manifest.json").exists()
