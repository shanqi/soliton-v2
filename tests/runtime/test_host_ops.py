"""The prototype runtime's host ops against the compiler's interpreter (ADR-034: the runtime implements each host op
as the interpreter does), and the bundle reader's refusals (its field tables the schema's), its content hash, and
what it reads of a bundle on disk: nothing through a symbolic link, and no manifest path that leaves the bundle."""
import json
import pathlib
import struct
import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from swift_fixtures import (
    LARGE,
    LOOKUPS,
    PICTURES,
    PLACEHOLDERS,
    SMALL,
    WINDOWS,
    WRITTEN,
    cluster_cases,
    drawn,
    positions,
)

from soliton.interp import lowered
from soliton.interp import pictures as reference_pictures
from soliton_runtime import bundle, pictures, prototype


class FakeSession:
    def __init__(self, table=None):
        self.runtime = type("R", (), {"table": table, "tables": {}})()
        self.sampler = prototype.greedy


def same(runtime_out, reference_out):
    assert len(runtime_out) == len(reference_out)
    for a, b in zip(runtime_out, reference_out, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("attrs", [{"dims": 16, "base": 1e7, "scale": 1.0, "chunk": 1, "dtype": "fp16"},
                                   {"dims": 64, "base": 1e4, "scale": 0.5, "chunk": 64, "dtype": "fp16"},
                                   {"dims": 32, "base": 1e6, "chunk": 8, "dtype": "fp32"},
                                   {"dims": 8, "inverse_frequencies": [1.0, 0.03, 0.0, 0.0], "chunk": 4,
                                    "dtype": "fp16"}])
@pytest.mark.parametrize("offset", [0, 13, 8191])
def test_rope_tables(attrs, offset):
    args = [np.array(offset, np.int32)]
    same(prototype.rope_tables(FakeSession(), args, attrs), lowered.rope_tables(args, attrs))


@pytest.mark.parametrize("offset, chunk, length", [(0, 1, None), (5, 1, None), (0, 8, 8), (3, 8, 5), (16, 8, 0)])
def test_make_mask(offset, chunk, length):
    attrs = {"capacity": 32, "chunk": chunk, "pattern": "readonly_io", "dtype": "fp16"}
    args = [np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
    same(prototype.make_mask(FakeSession(), args, attrs), lowered.make_mask(args, attrs))


@pytest.mark.parametrize("offset, chunk, length", WINDOWS)
def test_make_mask_of_a_window(offset, chunk, length):
    """Query i reads the real positions from offset + i − W + 1 to its own, of a window's columns and the chunk's."""
    attrs = {"capacity": 6, "chunk": chunk, "pattern": "readonly_io", "dtype": "fp16", "window": 6}
    args = [np.array(offset, np.int32)] + ([] if length is None else [np.array([length], np.int32)])
    got = prototype.make_mask(FakeSession(), args, attrs)
    same(got, lowered.make_mask(args, attrs))
    for i in range(chunk):
        read = {offset - 6 + j for j in range(6 + chunk) if got[0][0, j, 0, i] == 0}
        assert read == {p for p in range(offset + i - 5, offset + i + 1)
                        if 0 <= p < offset + (chunk if length is None else length)}, i


@pytest.mark.parametrize("window, offset", [(6, 0), (6, 4), (6, 6), (6, 15), (16, 16), (1, 3)])
def test_kv_window(window, offset):
    cache = np.random.default_rng(5).standard_normal((1, 3, 1, 16)).astype(np.float16)
    args, attrs = [cache, np.array(offset, np.int32)], {"window": window}
    same(prototype.kv_window(FakeSession(), args, attrs), lowered.kv_window(args, attrs))


@pytest.mark.parametrize("capacity, window, offset", WRITTEN)
def test_one_row_over_a_cache_that_holds_it(capacity, window, offset):
    """The mask and the window (`state_blend`): the last W positions up to the offset, or every one."""
    given = {} if window is None else {"window": window}
    attrs = {"capacity": capacity, "chunk": 1, "pattern": "state_blend", "dtype": "fp16", **given}
    args = [np.array(offset, np.int32)]
    got = prototype.make_mask(FakeSession(), args, attrs)
    same(got, lowered.make_mask(args, attrs))
    first = 0 if window is None else offset - window + 1                              # the position of its column 0
    assert {first + j for j in np.flatnonzero(got[0].reshape(-1) == 0)} == set(range(max(0, first), offset + 1))
    if window is not None:
        cache = np.broadcast_to(np.arange(1, 33, dtype=np.float16), (1, 2, 1, 32))
        args, attrs = [cache, np.array(offset, np.int32)], {"window": window, "pattern": "state_blend"}
        got = prototype.kv_window(FakeSession(), args, attrs)
        same(got, lowered.kv_window(args, attrs))
        assert [int(x) for x in got[0][0, 0, 0]] == [max(0, p + 1) for p in range(first, offset + 1)]


def test_masks_over_a_written_cache_are_one_row_s():
    attrs = {"capacity": 32, "chunk": 8, "pattern": "state_blend", "dtype": "fp16"}
    with pytest.raises(bundle.BundleError, match="not state_blend for 8 rows"):
        prototype.make_mask(FakeSession(), [np.array(0, np.int32)], attrs)


def test_cluster_sample_picks_the_references_token(tmp_path):
    for i, c in enumerate(cluster_cases()):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "embedding.safetensors").write_bytes(bytes(c["parts"]))
        (d / "embedding.json").write_text(json.dumps(c["described"]))
        session = FakeSession()
        session.runtime.tables = {"host/clusters": prototype.ClusterTable(d)}
        for p in c["picked"]:
            args = [np.array(a["bits"], np.uint16).view(np.float16).reshape(a["shape"]) for a in p["args"]]
            assert prototype.cluster_sample(session, args, c["attrs"], "host/clusters")[0].tolist() == [p["token"]]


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


def test_a_window_and_a_store_of_several_caches():
    """One cache's channels after another's, as each alone; a store writes every cache in place."""
    rng, at = np.random.default_rng(3), np.array(7, np.int32)
    caches = [rng.standard_normal((1, c, 1, 16)).astype(np.float16) for c in (3, 5, 2)]
    for attrs in ({"window": 6}, {"window": 6, "pattern": "state_blend"}):
        got = prototype.kv_window(FakeSession(), [*caches, at], attrs)
        same(got, lowered.kv_window([*caches, at], attrs))
        np.testing.assert_array_equal(got[0], np.concatenate(
            [prototype.kv_window(FakeSession(), [c, at], attrs)[0] for c in caches], 1))
    new, lengths = rng.standard_normal((1, 10, 1, 5)).astype(np.float16), np.array([3])
    mine = [c.copy() for c in caches]
    got = prototype.kv_store(FakeSession(), [*mine, new, at, lengths], {"caches": 3})
    same(got, lowered.kv_store([*caches, new, at, lengths], {"caches": 3}))
    assert len(got) == 3 and all(a is b for a, b in zip(got, mine, strict=True))
    for g, c, (a, b) in zip(got, caches, ((0, 3), (3, 8), (8, 10)), strict=True):
        np.testing.assert_array_equal(g, lowered.kv_store([c, new[:, a:b], at, lengths], {})[0])


def test_logits_merge_and_greedy_sample():
    rng = np.random.default_rng(2)
    shards = [rng.standard_normal((1, n, 1, 3)).astype(np.float32) for n in (5, 7, 4)]
    merged = prototype.logits_merge(FakeSession(), shards, {})
    same(merged, lowered.logits_merge(shards, {}))
    same(prototype.sample(FakeSession(), merged, {}), lowered.sample(merged, {}))


@pytest.mark.parametrize("change", LOOKUPS, ids=str)
def test_embedding_lookup_dequantizes_the_tables_rows(tmp_path, change):
    """An MLX 4-bit table written as the bundle writer writes host/embedding: rows, or a range of their columns, scaled
    or not, equal the interpreter's lookup and MLX's."""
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
    begin, end = change.get("columns", [0, 128])
    attrs = {"shape": [1, end - begin, 1, 5], "layout": "bc1s", "dtype": "fp16", **change}
    named = FakeSession()
    named.runtime.tables = {"host/rows": prototype.EmbeddingTable(tmp_path)}
    got = prototype.embedding_lookup(FakeSession(prototype.EmbeddingTable(tmp_path)), [ids], attrs)
    same(got, prototype.embedding_lookup(named, [ids], attrs, table="host/rows"))
    stored = tuple(np.asarray(a.view(mx.uint16) if k != "t.weight" else a) for k, a in
                   {k: v for k, (v, _) in parts.items()}.items())
    stored = (stored[0], (np.asarray(stored[1], np.uint32) << 16).view(np.float32),
              (np.asarray(stored[2], np.uint32) << 16).view(np.float32))
    want = lowered.embedding_lookup([stored, ids], {**fmt, **attrs})
    same(got, want)
    scale, rows = change.get("scale", 1.0), np.asarray(q(mx.array(ids)).astype(mx.float32))
    np.testing.assert_allclose(got[0][0, :, 0, :].T, rows[:, begin:end] * scale, atol=1e-2 * max(scale, 1))


@pytest.mark.parametrize("rows", [None, 2])
def test_a_lookup_takes_a_placeholders_row_from_the_caller_or_from_another_token(rows):
    """Token 3's rows are the caller's, in order and unscaled; a third 3 past the given rows (a chunk's padding) keeps
    its own row, as every one does when none are given. Token 39 reads token 0's row. As the interpreter's lookup."""
    rng = np.random.default_rng(0)
    table, given = rng.standard_normal((40, 24)).astype(np.float32), rng.standard_normal((2, 24)).astype(np.float32)
    ids, attrs = np.array([7, 3, 39, 3, 3], np.int32), {"dtype": "fp32", "scale": 2.0, "placeholders": PLACEHOLDERS}
    session = FakeSession(types.SimpleNamespace(rows=lambda i: table[i]))
    got = prototype.embedding_lookup(session, [ids], attrs, **({} if rows is None else {"given": given}))
    want = 2 * table[[7, 3, 0, 3, 3]]
    if rows is not None:
        want[[1, 3]] = given
    np.testing.assert_array_equal(got[0][0, :, 0, :].T, want)
    same(got, lowered.embedding_lookup([table, ids, *([] if rows is None else [given])], attrs))


@pytest.mark.parametrize("attrs, size", [*((SMALL, s) for s in PICTURES), (LARGE, (800, 1280)), (LARGE, (700, 520))],
                         ids=str)
def test_image_patches(attrs, size):
    """What the host makes of a picture for an encoder, and the rows it gives, as the interpreter's reference; a size
    of no pixels is refused."""
    table = positions(attrs, 8)
    got = pictures.image_patches(table, drawn(*size), attrs)
    same(got, reference_pictures.image_patches([table, drawn(*size)], attrs))
    real = int((got[4] == 0).sum())
    assert real == np.prod(pictures.grid(*size, attrs)) and real % attrs["cell"] ** 2 == 0
    with pytest.raises(ValueError, match="a picture of 5 x 0 pixels"):
        pictures.grid(0, 5, attrs)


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
    ({"components": [{"name": "text", "states": [], "step_programs": {
        "d": [{"op": "host.embedding_lookup", "table": "host/rows", "scale": 2.0}]}}]},
     "a host.embedding_lookup step with unknown fields scale"),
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


def test_the_hash_refuses_a_symbolic_link_as_the_writer_does(tmp_path):
    """A directory behind a symbolic link was outside both hashes (they walked past it), and a link to a file was
    followed: a bundle holds directories and regular files only, and the reader's hash and the writer's refuse
    anything else, with one message."""
    from soliton import bundle as writer

    root, outside = tmp_path / "b.soliton", tmp_path / "outside"
    (root / "components").mkdir(parents=True)
    outside.mkdir()
    (outside / "weight.bin").write_bytes(b"\0\1")
    (root / "manifest.json").write_text(json.dumps({"format": "soliton-bundle", "content_hash": ""}))
    assert bundle.content_hash(root) == writer.content_hash(root)
    for name, target in (("components/extra", outside), ("components/weight.bin", outside / "weight.bin")):
        (root / name).symlink_to(target)
        for hashed, error in ((bundle.content_hash, bundle.BundleError), (writer.content_hash, writer.BundleError)):
            with pytest.raises(error, match=f"{name} is a symbolic link"):
                hashed(root)
        (root / name).unlink()
    assert bundle.content_hash(root) == writer.content_hash(root)


def synthetic(root, embedding="host/embedding", package="components/text/sb00.mlpackage"):
    """A bundle without models at `root`: a manifest whose `chat` pipeline names `embedding` and whose one function
    names `package`, an fp16 embedding table of 4 rows × 2 in host/embedding/, and the content hash of it all."""
    table = root / "host" / "embedding"
    table.mkdir(parents=True)
    header = json.dumps({"e": {"dtype": "F16", "shape": [4, 2], "data_offsets": [0, 16]}}).encode()
    (table / "embedding.safetensors").write_bytes(struct.pack("<Q", len(header)) + header +
                                                  np.arange(8, dtype=np.float16).tobytes())
    (table / "embedding.json").write_text(json.dumps({"format": {"kind": "fp16"}, "tensors": ["e"]}))
    m = manifest(
        components=[{"name": "text", "states": [], "step_programs": {}, "functions": [
            {"package": package, "name": "decode_t16", "load": "eager", "inputs": [], "outputs": []}]}],
        pipelines=[{"name": "chat", "driver": "autoregressive", "components": ["text"],
                    "host": {"embedding": embedding}}], content_hash="")
    (root / "manifest.json").write_text(json.dumps(m))
    m["content_hash"] = bundle.content_hash(root)
    (root / "manifest.json").write_text(json.dumps(m))
    return root


def outside_table(tmp_path):
    """The embedding table of a synthetic bundle, copied beside it (tmp_path/outside/embedding)."""
    import shutil

    shutil.copytree(tmp_path / "b.soliton" / "host" / "embedding", tmp_path / "outside" / "embedding")
    return tmp_path / "outside"


@pytest.mark.parametrize("field", ["embedding", "package"])
@pytest.mark.parametrize("path", ["../outside/embedding", "host/../../outside/embedding", "ABSOLUTE", "LINKED"])
def test_the_reader_refuses_a_manifest_path_that_leaves_the_bundle(tmp_path, field, path):
    """A pipeline's host data and a function's package must stay inside the bundle: an absolute path, a `..` and a
    symbolic link on the way are refused when the bundle is read (only the schema's pattern said so before, and the
    prototype read `../outside/embedding` from outside)."""
    root = synthetic(tmp_path / "b.soliton")
    assert bundle.Bundle(root, check_hash=True, os_version="27.2").manifest["content_hash"]
    outside = outside_table(tmp_path)
    if path == "LINKED":
        import shutil

        shutil.rmtree(root / "host")
        (root / "host").symlink_to(outside)
    named = {"ABSOLUTE": str(outside / "embedding"), "LINKED": "host/embedding"}.get(path, path)
    m = json.loads((root / "manifest.json").read_text())
    if field == "embedding":
        m["pipelines"][0]["host"]["embedding"] = named
    else:
        m["components"][0]["functions"][0]["package"] = named
    (root / "manifest.json").write_text(json.dumps(m))
    message = "passes the symbolic link host" if path == "LINKED" else "which leaves the bundle"
    with pytest.raises(bundle.BundleError, match=message):
        bundle.Bundle(root, os_version="27.2")


def test_the_prototype_reads_no_table_outside_the_bundle(tmp_path, monkeypatch):
    """The prototype runtime opened the embedding table wherever the manifest's path led; it is refused now, and a
    function's compiled model is found only inside the bundle."""
    monkeypatch.setattr(bundle.platform, "mac_ver", lambda: ("27.2", ("", "", ""), "arm64"))
    root = synthetic(tmp_path / "b.soliton")
    runtime = prototype.Runtime(root, "cpu_only")
    assert runtime.table.tensors["e"].shape == (4, 2)
    outside_table(tmp_path)
    m = json.loads((root / "manifest.json").read_text())
    m["pipelines"][0]["host"]["embedding"] = "../outside/embedding"
    (root / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(bundle.BundleError, match="pipeline chat names ../outside/embedding, which leaves the bundle"):
        prototype.Runtime(root, "cpu_only")
    with pytest.raises(bundle.BundleError, match="leaves the bundle"):
        runtime.bundle.inside("components/text/../../../outside/compiled/sb00.mlmodelc", "function sb00.decode_t16")


def test_a_tampered_bundle_is_refused_with_the_hash_check_on(tmp_path):
    """With `check_hash`, the reader opens a bundle whose files are the ones its hash names, and refuses one with a
    changed file, an added file, or a directory behind a symbolic link (which the hash used to walk past, so such a
    bundle opened)."""
    root = synthetic(tmp_path / "b.soliton")
    table = root / "host" / "embedding" / "embedding.safetensors"
    original = table.read_bytes()

    def opened():
        return bundle.Bundle(root, check_hash=True, os_version="27.2")

    assert opened().component("text")["name"] == "text"
    table.write_bytes(original[:-1] + b"\x7f")
    with pytest.raises(bundle.BundleError, match="its files do not match its content hash"):
        opened()
    assert bundle.Bundle(root, os_version="27.2")               # unchecked, as before: the caller's choice
    table.write_bytes(original)
    assert opened()
    (root / "host" / "added.bin").write_bytes(b"\0")
    with pytest.raises(bundle.BundleError, match="its files do not match its content hash"):
        opened()
    (root / "host" / "added.bin").unlink()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "weight.bin").write_bytes(b"\0")
    (root / "components").mkdir()
    (root / "components" / "extra").symlink_to(tmp_path / "outside")
    with pytest.raises(bundle.BundleError, match="components/extra is a symbolic link"):
        opened()
