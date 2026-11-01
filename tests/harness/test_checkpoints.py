"""soliton_harness.checkpoints: checkpoint folders, their content hashes and vocabulary sizes."""
import hashlib
import json
import os

from soliton_harness import checkpoints


def snapshot(hub, files):
    """A Hugging Face cache layout: blobs named by content hash, a snapshot that links to them."""
    blobs, snap = hub / "blobs", hub / "snapshots" / "0123abcd"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    for name, data in files.items():
        blob = blobs / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        os.symlink(os.path.relpath(blob, snap), snap / name)
    return snap


def plain(folder, files):
    folder.mkdir()
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


FILES = {"config.json": b'{"vocab_size": 7}', "model.safetensors": b"weights"}


def test_a_snapshot_hashes_blob_names_not_contents(tmp_path):
    snap = snapshot(tmp_path / "hub", FILES)
    before = checkpoints.content_hash(snap)
    (snap / "model.safetensors").resolve().write_bytes(b"other")  # same blob name, new content
    assert checkpoints.content_hash(snap) == before


def test_a_plain_folder_hashes_contents_and_names(tmp_path):
    folder = plain(tmp_path / "ckpt", FILES)
    before = checkpoints.content_hash(folder)
    assert before.startswith("sha256:")
    (folder / "model.safetensors").write_bytes(b"other")
    changed = checkpoints.content_hash(folder)
    (folder / "model.safetensors").rename(folder / "weights.safetensors")
    assert len({before, changed, checkpoints.content_hash(folder)}) == 3


def test_resolve_keeps_a_local_folder(tmp_path):
    folder = plain(tmp_path / "ckpt", FILES)
    assert checkpoints.resolve(folder) == folder


def test_vocab_size_reads_the_top_level_or_the_text_config(tmp_path):
    assert checkpoints.vocab_size(plain(tmp_path / "a", FILES)) == 7
    nested = {"config.json": json.dumps({"text_config": {"vocab_size": 9}}).encode()}
    assert checkpoints.vocab_size(plain(tmp_path / "b", nested)) == 9
