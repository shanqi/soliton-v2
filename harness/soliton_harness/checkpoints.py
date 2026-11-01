"""Checkpoints the harness runs: where their files are, and the content hash that names them in run plans and
reference keys.
"""
import hashlib
import json
import pathlib


def resolve(checkpoint, revision=None):
    """A local checkpoint directory: the path as given, or a Hugging Face repo's snapshot (downloaded if needed)."""
    path = pathlib.Path(checkpoint).expanduser()
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(checkpoint, revision=revision))


def content_hash(path):
    """Content hash of a checkpoint directory. A Hugging Face snapshot links each file to a blob named by its
    content hash, so the blob name stands in for the content; other files are read."""
    digest = hashlib.sha256()
    for file in sorted(p for p in pathlib.Path(path).rglob("*") if p.is_file()):
        target = file.resolve()
        content = (target.name if file.is_symlink() and target.parent.name == "blobs"
                   else hashlib.sha256(file.read_bytes()).hexdigest())
        digest.update(f"{file.relative_to(path).as_posix()}\0{content}\n".encode())
    return "sha256:" + digest.hexdigest()


def vocab_size(path):
    config = json.loads((pathlib.Path(path) / "config.json").read_text(encoding="utf-8"))
    return config.get("vocab_size") or config["text_config"]["vocab_size"]
