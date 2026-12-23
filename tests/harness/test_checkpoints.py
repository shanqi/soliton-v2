"""soliton_harness.checkpoints: checkpoint folders, their content hashes and vocabulary sizes."""
import hashlib
import json
import os

import pytest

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


@pytest.mark.parametrize("name", ["qwen3.5-0.8b-4bit", "/nowhere/qwen3.5-0.8b-4bit", "a/b/c"])
def test_resolve_refuses_a_name_that_is_no_directory_and_no_repo_id(name):
    """A bundle converted from a directory records the directory's name alone: nothing is asked of the hub for it."""
    with pytest.raises(FileNotFoundError, match="neither a directory here nor a Hugging Face repo id .*--reference"):
        checkpoints.resolve(name)


def test_vocab_size_reads_the_top_level_or_the_text_config(tmp_path):
    assert checkpoints.vocab_size(plain(tmp_path / "a", FILES)) == 7
    nested = {"config.json": json.dumps({"text_config": {"vocab_size": 9}}).encode()}
    assert checkpoints.vocab_size(plain(tmp_path / "b", nested)) == 9


def test_a_blob_the_cache_links_on_is_still_hashed_by_its_name(tmp_path):
    """The Hugging Face cache may link a blob on to storage of its own (blobs/<sha256> -> ../store/ab/<sha256>), so
    resolving the whole chain misses the blob's name. Only the snapshot's own link is followed, and the file is never
    read: here it cannot be, as it holds no read permission. Hashing a 27B checkpoint read 16 GB, 5 GB at a time,
    before this (the 2026-11-04 incident)."""
    hub = tmp_path / "hub"
    snap = snapshot(hub, FILES)
    reference = checkpoints.content_hash(snap)
    store = hub / "store" / "ab"
    store.mkdir(parents=True)
    for blob in sorted((hub / "blobs").iterdir()):
        moved = store / blob.name
        blob.rename(moved)
        os.symlink(os.path.relpath(moved, blob.parent), blob)
        moved.chmod(0)
    try:
        assert checkpoints.content_hash(snap) == reference
    finally:
        for moved in store.iterdir():
            moved.chmod(0o644)


def test_a_file_is_hashed_in_chunks_as_a_whole(tmp_path, monkeypatch):
    data = bytes(range(256)) * 1000
    (tmp_path / "f").write_bytes(data)
    monkeypatch.setattr(checkpoints, "CHUNK", 4096)
    assert checkpoints.file_digest(tmp_path / "f") == hashlib.sha256(data).hexdigest()


def test_links_to_snapshot_files_reach_the_same_blobs(tmp_path):
    """A folder of links to a snapshot's files is hashed as the snapshot is: hop by hop, to the blob, whose name stands
    in for its content. The blobs are never read: here they cannot be, as they hold no read permission (their names
    are their contents' SHA-256, so a digest read from them would match)."""
    snap = snapshot(tmp_path / "hub", FILES)
    reference = checkpoints.content_hash(snap)
    folder = tmp_path / "links"
    folder.mkdir()
    for name in FILES:
        os.symlink(snap / name, folder / name)
    blobs = sorted((tmp_path / "hub" / "blobs").iterdir())
    for blob in blobs:
        blob.chmod(0)
    try:
        assert checkpoints.content_hash(folder) == reference
    finally:
        for blob in blobs:
            blob.chmod(0o644)


def test_a_blob_name_that_is_no_digest_is_not_trusted(tmp_path):
    """Only a git blob id or a SHA-256 stands in for a file's content; a blob of any other name is read."""
    hub = tmp_path / "hub"
    blobs, snap = hub / "blobs", hub / "snapshots" / "0123abcd"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    (blobs / "not-a-digest").write_bytes(b"weights")
    os.symlink(os.path.relpath(blobs / "not-a-digest", snap), snap / "model.safetensors")
    assert checkpoints.blob_name(snap / "model.safetensors") is None
    read = plain(tmp_path / "p", {"model.safetensors": b"weights"})
    assert checkpoints.content_hash(snap) == checkpoints.content_hash(read)
