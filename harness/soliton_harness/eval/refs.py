"""The reference cache behind `soliton eval refs`.

An entry holds what reference mode (reference.py) measured on a pinned prompt set (prompts.py). It is keyed by
(checkpoint hash, MLX version, mode, dataset revision, protocol hash) as ADR-019 requires. It lives in
<store>/refs/<id>/ as meta.json (key, settings, versions and, per prompt, the tokens, the evaluated positions,
the greedy continuation and its margins) and logprobs.npy (fp16, prompts x positions x vocabulary). An entry
is built in a folder of its own and renamed into place once complete, so a failed build leaves nothing.
Superblock boundary hidden states join when model packages define superblocks (M1).
"""
import hashlib
import importlib.metadata
import json
import os
import pathlib
import shutil
import subprocess
import sys

from .. import checkpoints
from . import prompts, reference

FORMAT = "soliton-refs"
TIMEOUT_S = 4 * 3600


class RefsError(RuntimeError):
    """A reference entry that could not be built or read."""


def sha256(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protocol(positions):
    return {"teacher_forced": {"positions": positions, "from": "the end of each prompt"},
            "continuation": {"tokens": reference.CONTINUATION, "sampling": "greedy"},
            "logprobs": "float16", "tokenization": "tokenizer.encode, no chat template"}


def key(digest, prompt_set, positions):
    """An entry's cache key and the id derived from it."""
    entry_key = {"checkpoint_hash": digest, "mlx": importlib.metadata.version("mlx"), "mode": reference.MODE,
                 "dataset": prompts.revision(prompt_set), "protocol": sha256(protocol(positions))}
    return entry_key, sha256(entry_key)[len("sha256:"):][:16]


def run_reference(argv, timeout_s=TIMEOUT_S):
    """Run reference mode in its own process with TF32 off; its progress goes to stderr."""
    proc = subprocess.run(argv, env={**os.environ, "MLX_ENABLE_TF32": "0"}, timeout=timeout_s)
    if proc.returncode:
        raise RefsError(f"the reference process exited with status {proc.returncode}")


def refs(checkpoint, *, revision=None, prompt_set="v1", positions=32, root="harness/results",
         runner=run_reference):
    """The reference entry of a checkpoint, built unless cached; returns (folder, meta, built)."""
    path = checkpoints.resolve(checkpoint, revision)
    entry_key, entry_id = key(checkpoints.content_hash(path), prompt_set, positions)
    folder = pathlib.Path(root) / "refs" / entry_id
    if (folder / "meta.json").exists():
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("key") != entry_key:
            raise RefsError(f"{folder} holds an entry with another key")
        return folder, meta, False
    building = folder.with_name(f".building-{entry_id}-{os.getpid()}")
    building.mkdir(parents=True)
    try:
        runner([sys.executable, "-m", "soliton_harness.eval.reference", "--checkpoint", str(path),
                "--prompts", prompt_set, "--positions", str(positions), "--out", str(building)])
        build = json.loads((building / "build.json").read_text(encoding="utf-8"))
        if build["versions"]["mlx"] != entry_key["mlx"]:
            raise RefsError(f"the reference process ran MLX {build['versions']['mlx']}, not {entry_key['mlx']}")
        meta = {"format": FORMAT, "format_version": 1, "id": entry_id, "key": entry_key,
                "checkpoint": {"name": str(checkpoint), "revision": revision}, **build}
        (building / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
        (building / "build.json").unlink()
        building.rename(folder)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return folder, meta, True


def run_command(args):
    if args.positions < 1:
        print("error: --positions must be at least 1")
        return 2
    print(f"eval refs {args.checkpoint}: prompt set {args.prompts}, {args.positions} positions per prompt")
    try:
        folder, meta, built = refs(args.checkpoint, revision=args.revision, prompt_set=args.prompts,
                                   positions=args.positions, root=args.store)
    except (RefsError, subprocess.TimeoutExpired, OSError) as exc:
        print(f"error: {exc}")
        return 1
    settings = meta["settings"]
    print(f"{'built' if built else 'cached'}: {folder} ({len(meta['prompts'])} prompts, {settings['device']}, "
          f"{settings['activations']} activations, matmul check {settings['tf32']['matmul_error']:.1e})")
    return 0
