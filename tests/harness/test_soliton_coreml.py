"""The Soliton engines' view of a bundle (`soliton_coreml.describe`): a bench hashes its bundle's files against the
content hash it records, once, before the first run. A bundle without models, read as on macOS 27, so that this runs
wherever the tests do."""
import json
import struct

import pytest

from soliton_harness.engines import soliton_coreml
from soliton_runtime import bundle as bundles


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """A bundle without models: a `text` component with one KV state, an embedding table and its content hash."""
    monkeypatch.setattr(bundles.platform, "mac_ver", lambda: ("27.2", ("", "", ""), "arm64"))
    root = tmp_path / "tiny.soliton"
    table = root / "host" / "embedding"
    table.mkdir(parents=True)
    header = json.dumps({"e": {"dtype": "F16", "shape": [4, 2], "data_offsets": [0, 16]}}).encode()
    (table / "embedding.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(16))
    (table / "embedding.json").write_text(json.dumps({"format": {"kind": "fp16"}, "tensors": ["e"]}))
    manifest = {"format": "soliton-bundle", "format_version": 1, "status": "converted",
                "model": {"family": "qwen3_5", "source": "tiny", "revision": None},
                "backend": {"kind": "coreml", "min_os": {"macOS": "27.0.1"}},
                "components": [{"name": "text", "kind": "decoder", "compute_policy": "ne", "dims": {"vocab": 4},
                                "states": [{"kind": "kv", "layers": [0], "shape_per_layer": [1, 2, 1, "T"],
                                            "dtype": "fp16", "names": ["kv_k"], "buckets": [16, 64],
                                            "pattern": "readonly_io"}],
                                "functions": [], "step_programs": {}}],
                "pipelines": [{"name": "chat", "driver": "autoregressive", "components": ["text"],
                               "host": {"embedding": "host/embedding"}}], "content_hash": ""}
    (root / "manifest.json").write_text(json.dumps(manifest))
    manifest["content_hash"] = bundles.content_hash(root)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_a_bench_describes_a_bundle_whose_files_are_its_hashs(tiny):
    info = soliton_coreml.describe(tiny)
    assert info.content_hash == bundles.content_hash(tiny) and info.buckets == (16, 64) and info.vocab == 4
    assert (info.source, info.revision) == ("tiny", None)


def test_a_bench_refuses_a_bundle_changed_since_it_was_written(tiny, monkeypatch):
    """`soliton bench` recorded a bundle's content hash without checking it (`soliton eval` checked): a bundle whose
    weights were changed after packaging was benched under the hash of the bundle it no longer was. describe()
    hashes the files, once for the bench, and refuses it; so it does a directory behind a symbolic link."""
    table = tiny / "host" / "embedding" / "embedding.safetensors"
    table.write_bytes(table.read_bytes()[:-1] + b"\x7f")
    with pytest.raises(soliton_coreml.BundleRefused, match="its files do not match its content hash"):
        soliton_coreml.describe(tiny)
    assert soliton_coreml.describe(tiny, verify_hash=False).vocab == 4      # asked for by name, never the default
    table.write_bytes(table.read_bytes()[:-1] + b"\0")
    calls = []
    hashed = bundles.content_hash
    monkeypatch.setattr(bundles, "content_hash", lambda path: calls.append(path) or hashed(path))
    assert soliton_coreml.describe(tiny).vocab == 4 and len(calls) == 1         # one hashing of the bundle
    (tiny / "components").mkdir()
    (tiny / "components" / "extra").symlink_to(tiny.parent)
    with pytest.raises(soliton_coreml.BundleRefused, match="components/extra is a symbolic link"):
        soliton_coreml.describe(tiny)
