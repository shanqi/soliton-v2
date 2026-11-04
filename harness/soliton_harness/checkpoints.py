"""Checkpoints the harness runs: where their files are, and the content hash that names them in run plans and
reference keys.
"""
import hashlib
import json
import os
import pathlib

CHUNK = 1 << 24


def resolve(checkpoint, revision=None):
    """A local checkpoint directory: the path as given, or a Hugging Face repo's snapshot (downloaded if needed)."""
    path = pathlib.Path(checkpoint).expanduser()
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(checkpoint, revision=revision))


def file_digest(path):
    """The SHA-256 of a file's content, read in chunks so that a large file never sits in memory whole."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def content_hash(path):
    """Content hash of a checkpoint directory. A Hugging Face snapshot links each file to a blob named by its
    content hash (an LFS file's SHA-256, a small file's git blob id), so the blob name stands in for the content:
    only the snapshot's own link is read, since the cache may link a blob on to storage of its own. Other files are
    read, in chunks."""
    digest = hashlib.sha256()
    for file in sorted(p for p in pathlib.Path(path).rglob("*") if p.is_file()):
        link = pathlib.PurePath(os.readlink(file)) if file.is_symlink() else None
        content = link.name if link is not None and link.parent.name == "blobs" else file_digest(file)
        digest.update(f"{file.relative_to(path).as_posix()}\0{content}\n".encode())
    return "sha256:" + digest.hexdigest()


def vocab_size(path):
    config = json.loads((pathlib.Path(path) / "config.json").read_text(encoding="utf-8"))
    return config.get("vocab_size") or config["text_config"]["vocab_size"]
