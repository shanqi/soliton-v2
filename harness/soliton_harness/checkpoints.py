"""Checkpoints the harness runs: where their files are, and the content hash that names them in run plans and
reference keys.
"""
import hashlib
import json
import os
import pathlib
import re

CHUNK = 1 << 24
BLOB_NAME = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")   # a git blob id (small files) or a SHA-256 (LFS files)
REPO_ID = re.compile(r"[\w.-]+/[\w.-]+")                # a Hugging Face repo id: org/name
MAX_HOPS = 40


def resolve(checkpoint, revision=None):
    """A local checkpoint directory: the path as given, or a Hugging Face repo's snapshot (downloaded if needed).
    FileNotFoundError for a name that is neither: a bundle converted from a directory records the directory's name
    alone, never its path, so whoever runs such a bundle names the checkpoint."""
    path = pathlib.Path(checkpoint).expanduser()
    if path.exists():
        return path
    if not REPO_ID.fullmatch(str(checkpoint)):
        raise FileNotFoundError(f"{checkpoint} is neither a directory here nor a Hugging Face repo id (org/name): "
                                "name the checkpoint's directory with --reference (soliton eval) or --checkpoint "
                                "(soliton bench)")
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(checkpoint, revision=revision))


def file_digest(path):
    """The SHA-256 of a file's content, read in chunks so that a large file never sits in memory whole."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def blob_name(file):
    """The name of the Hugging Face blob a file links to: following its links one hop at a time, the first that lands
    in a `blobs` folder, if that name is a git blob id or a SHA-256; None for a file that reaches no such blob. The
    chain is not resolved past that hop, since the cache may link a blob on to storage of its own."""
    path = pathlib.Path(file)
    for _ in range(MAX_HOPS):
        if not path.is_symlink():
            return None
        target = pathlib.Path(os.readlink(path))
        target = target if target.is_absolute() else path.parent / target
        if target.parent.name == "blobs" and BLOB_NAME.fullmatch(target.name):
            return target.name
        path = target
    return None


def content_hash(path):
    """Content hash of a checkpoint directory. A Hugging Face snapshot links each file to a blob named by its
    content hash (an LFS file's SHA-256, a small file's git blob id), so the blob name stands in for the content
    (`blob_name`); other files are read, in chunks."""
    digest = hashlib.sha256()
    for file in sorted(p for p in pathlib.Path(path).rglob("*") if p.is_file()):
        content = blob_name(file) or file_digest(file)
        digest.update(f"{file.relative_to(path).as_posix()}\0{content}\n".encode())
    return "sha256:" + digest.hexdigest()


def vocab_size(path):
    config = json.loads((pathlib.Path(path) / "config.json").read_text(encoding="utf-8"))
    return config.get("vocab_size") or config["text_config"]["vocab_size"]
