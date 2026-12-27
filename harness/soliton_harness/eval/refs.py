"""The reference cache behind `soliton eval`.

An entry holds what reference mode (reference.py) measured on a pinned dataset (prompts.py, documents.py) under a
protocol. It is keyed by (checkpoint hash, MLX version, mode, dataset revision, protocol hash) as ADR-019 requires.
It lives in <store>/refs/<id>/ as meta.json (key, dataset, protocol, settings, versions and, per text, the tokens,
the evaluated positions and any greedy continuation and its margins), logprobs.npy (fp16, texts x positions x
vocabulary) and, when the protocol asks for boundaries, boundaries.npy (fp32, texts x positions x boundaries x
hidden). An entry is built in a folder of its own and renamed into place once complete, so a failed build leaves
nothing.

Protocols: `protocol` is M0's (the last positions of each prompt and a 32-token greedy continuation; its entries
stay valid); `oracle_protocol` adds chat templates; `document_protocol` evaluates documents after their own prefill
lengths, in 512-token chunks, with boundary hidden states; `band_protocol` evaluates the end of each position band.

`soliton eval refs <checkpoint>` builds M0's entry for a prompt set. `soliton eval refs <bundle>` builds the entries
`parity`, `oracles` (and, with --max-position, `long`) read for that bundle, against the checkpoint it was converted
from unless --reference names another.
"""
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

from .. import checkpoints
from . import documents, prompts, reference

FORMAT = "soliton-refs"
TIMEOUT_S = 4 * 3600
CHUNK = 512
RAW = "tokenizer.encode, no chat template"
COMMIT = re.compile(r"^[0-9a-f]{40}$")
CHAT = "raw texts through tokenizer.encode, chat messages through the tokenizer's chat template"


class RefsError(RuntimeError):
    """A reference entry that could not be built or read."""


def sha256(value):
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class Dataset:
    name: str
    revision: str
    items: tuple


def prompt_dataset(name):
    return Dataset(name, prompts.revision(name), tuple(prompts.PROMPT_SETS[name]))


def document_dataset(name):
    if name not in documents.DOCUMENT_SETS:
        raise RefsError(f"no document set {name}: the document sets are {sorted(documents.DOCUMENT_SETS)}")
    try:
        return Dataset(name, documents.revision(name), tuple(documents.texts(name)))
    except documents.DatasetError as exc:
        raise RefsError(str(exc)) from None


def dataset(name):
    """A pinned dataset by name: a prompt set or a document set."""
    if name in prompts.PROMPT_SETS:
        return prompt_dataset(name)
    if name in documents.DOCUMENT_SETS:
        return document_dataset(name)
    raise RefsError(f"no dataset {name}: the prompt sets are {sorted(prompts.PROMPT_SETS)}, the document sets "
                    f"{sorted(documents.DOCUMENT_SETS)}")


def protocol(positions):
    """M0's protocol: the last `positions` of each raw prompt from one pass, and a greedy continuation."""
    return {"teacher_forced": {"positions": positions, "from": "the end of each prompt"},
            "continuation": {"tokens": reference.CONTINUATION, "sampling": "greedy"},
            "logprobs": "float16", "tokenization": RAW}


def oracle_protocol(continuation=reference.CONTINUATION):
    """The oracle prompts: each prompt's last position and a greedy continuation, chat prompts templated."""
    return {"teacher_forced": {"positions": 1, "from": "the end of each prompt"},
            "continuation": {"tokens": continuation, "sampling": "greedy"}, "logprobs": "float16", "top2": "float32",
            "tokenization": CHAT}


def boundary_spec(layers, positions):
    return {"layers": list(layers), "positions": positions, "dtype": "float32"} if layers and positions else None


def document_protocol(prefill, positions, boundaries=None, chunk=CHUNK):
    """Documents evaluated at `positions` positions after each one's prefill length, the first of them with the hidden
    states leaving the boundary layers."""
    out = {"teacher_forced": {"positions": positions, "from": "after each document's prefill",
                              "prefill": list(prefill)},
           "chunk": chunk, "repeat": "first text", "logprobs": "float16", "top2": "float32", "tokenization": RAW}
    if boundaries:
        out["boundaries"] = boundaries
    return out


def band_protocol(bands, positions, chunk=CHUNK):
    """Documents evaluated at the last `positions` positions of each band [start, end)."""
    return {"teacher_forced": {"positions": positions, "from": "the end of each band",
                               "bands": [list(b) for b in bands]},
            "chunk": chunk, "repeat": "first text", "logprobs": "float16", "top2": "float32", "tokenization": RAW}


def key(digest, revision, protocol_value):
    """An entry's cache key and the id derived from it."""
    entry_key = {"checkpoint_hash": digest, "mlx": importlib.metadata.version("mlx"), "mode": reference.MODE,
                 "dataset": revision, "protocol": sha256(protocol_value)}
    return entry_key, sha256(entry_key)[len("sha256:"):][:16]


def run_reference(argv, timeout_s=TIMEOUT_S):
    """Run reference mode in its own process with TF32 off; its progress goes to stderr."""
    proc = subprocess.run(argv, env={**os.environ, "MLX_ENABLE_TF32": "0"}, timeout=timeout_s)
    if proc.returncode:
        raise RefsError(f"the reference process exited with status {proc.returncode}")


@dataclasses.dataclass(frozen=True)
class Entry:
    folder: pathlib.Path
    meta: dict
    built: bool

    @property
    def digest(self):
        """The full hash of the entry's key."""
        return sha256(self.meta["key"])

    def logprobs(self):
        import numpy as np

        return np.load(self.folder / self.meta["logprobs"]["file"], mmap_mode="r")

    def boundaries(self):
        import numpy as np

        found = self.meta.get("boundaries")
        return np.load(self.folder / found["file"], mmap_mode="r") if found else None

    def top2(self):
        """Each evaluated position's fp32 top-1 and runner-up ids (texts, positions, 2) and the gap between them
        (texts, positions), or None for an entry without them (M0's)."""
        import numpy as np

        found = self.meta.get("top2")
        if not found:
            return None
        return (np.load(self.folder / found["file"], mmap_mode="r"),
                np.load(self.folder / found["margins"], mmap_mode="r"))

    def ranges(self, index):
        """Text `index`'s evaluated positions as a list of [start, end) ranges."""
        evaluated = self.meta["prompts"][index]["evaluated"]
        return evaluated if isinstance(evaluated[0], list) else [evaluated]


def entry(checkpoint, *, revision=None, data=None, protocol_value=None, root="harness/results", runner=run_reference):
    """The reference entry of `checkpoint` on dataset `data` under `protocol_value`, built unless cached."""
    path = checkpoints.resolve(checkpoint, revision)
    entry_key, entry_id = key(checkpoints.content_hash(path), data.revision, protocol_value)
    folder = pathlib.Path(root) / "refs" / entry_id
    if (folder / "meta.json").exists():
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("key") != entry_key:
            raise RefsError(f"{folder} holds an entry with another key")
        built_with, running = meta.get("versions", {}).get("mlx_lm"), importlib.metadata.version("mlx-lm")
        if built_with != running:      # the key names MLX alone (ADR-019); mlx-lm runs the model and its templates
            raise RefsError(f"{folder} was built with mlx-lm {built_with}, not this {running}: build it again "
                            "elsewhere (another --store) or remove it")
        return Entry(folder, meta, False)
    building = folder.with_name(f".building-{entry_id}-{os.getpid()}")
    building.mkdir(parents=True)
    try:
        job = building / "job.json"
        job.write_text(json.dumps({"dataset": {"name": data.name, "revision": data.revision},
                                   "items": list(data.items), "protocol": protocol_value}, ensure_ascii=False),
                       encoding="utf-8")
        runner([sys.executable, "-m", "soliton_harness.eval.reference", "--checkpoint", str(path), "--job", str(job),
                "--out", str(building)])
        build = json.loads((building / "build.json").read_text(encoding="utf-8"))
        if build["versions"]["mlx"] != entry_key["mlx"]:
            raise RefsError(f"the reference process ran MLX {build['versions']['mlx']}, not {entry_key['mlx']}")
        snapshot = path.name if COMMIT.match(path.name) else None    # a Hugging Face snapshot is named by its commit
        meta = {"format": FORMAT, "format_version": 1, "id": entry_id, "key": entry_key,
                "checkpoint": {"name": str(checkpoint), "revision": revision, "snapshot": snapshot},
                "dataset": {"name": data.name, "revision": data.revision}, "protocol": protocol_value, **build}
        (building / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
        for name in ("build.json", "job.json"):
            (building / name).unlink()
        building.rename(folder)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return Entry(folder, meta, True)


def refs(checkpoint, *, revision=None, prompt_set="v1", positions=32, root="harness/results", runner=run_reference):
    """M0's reference entry of a checkpoint on a prompt set, built unless cached; returns (folder, meta, built)."""
    found = entry(checkpoint, revision=revision, data=prompt_dataset(prompt_set), protocol_value=protocol(positions),
                  root=root, runner=runner)
    return found.folder, found.meta, found.built


# ---------------------------------------------------------------------------------------------- bundles

def bundle_source(manifest, reference_checkpoint=None, revision=None):
    """The checkpoint a bundle's references come from: `reference_checkpoint` (with `revision`) if given, else the
    one the bundle was converted from, at its recorded revision."""
    if reference_checkpoint:
        return str(reference_checkpoint), revision
    model = manifest.get("model", {})
    if not model.get("source"):
        raise RefsError("the bundle records no source checkpoint; name one with --reference")
    return model["source"], revision or model.get("revision")


# a layer's state (`kv_k[3]`) or its own token rows (`layer_embeddings_3`): a layer that reads the KV cache of a
# layer before it has no state of its own
LAYER_BINDING = re.compile(r"(?:\[(\d+)\]|^layer_embeddings_(\d+))$")


def segments(component):
    """The segments of a bundle's decode program (`decode_program`), in program order, as (name, layer): each
    `predict` step whose function has an output of role `hidden_out`, named by its package and placed at the highest
    layer among the states it binds (`<name>[<layer>]`), the layer whose output it hands on. None when a segment binds
    no layered state or the layers do not rise, so that its boundary cannot be placed."""
    functions = {f"{pathlib.PurePosixPath(f['package']).stem}.{f['name']}": f for f in component["functions"]}
    program = decode_program(component)
    if program is None:
        return None
    found = []
    for step in component["step_programs"][program]:
        if step["op"] != "predict":
            continue
        roles = {o["name"]: o.get("role") for o in functions[step["function"]].get("outputs", [])}
        if "hidden_out" not in roles.values():
            continue
        bound = [*step.get("in", {}).values(), *step.get("states", [])]
        layers = [int(m.group(1) or m.group(2)) for b in bound if (m := LAYER_BINDING.search(b))]
        if not layers:
            return None
        found.append((step["function"].split(".", 1)[0], max(layers)))
    layers = [layer for _, layer in found]
    return found if found and layers == sorted(set(layers)) else None


def decode_program(component):
    """The decode program a session at the largest KV bucket runs (`decode_t<bucket>`), as both runtimes choose it;
    without KV buckets, the only decode program."""
    buckets = [b for st in component.get("states", []) if st.get("kind") == "kv" for b in st.get("buckets", [])]
    programs = [p for p in component["step_programs"] if p.startswith("decode")]
    if buckets and f"decode_t{max(buckets)}" in programs:
        return f"decode_t{max(buckets)}"
    return programs[0] if len(programs) == 1 else None


def boundary_layers(component):
    found = segments(component)
    return [layer for _, layer in found] if found else None


def report_entries(found, root):
    """The eval report's `refs.entries` for reference entries: one per kind each holds."""
    out = []
    for e in found:
        rel = e.folder.relative_to(pathlib.Path(root)).as_posix() if e.folder.is_relative_to(root) else str(e.folder)
        out.append({"kind": "logits", "key": e.digest, "path": f"{rel}/{e.meta['logprobs']['file']}"})
        if e.meta.get("boundaries"):
            out.append({"kind": "boundaries", "key": e.digest, "path": f"{rel}/{e.meta['boundaries']['file']}"})
        if any("continuation" in p for p in e.meta["prompts"]):
            out.append({"kind": "greedy", "key": e.digest, "path": f"{rel}/meta.json"})
    return out


def run_command(args):
    """`soliton eval refs <checkpoint>` (M0) or `soliton eval refs <bundle>`."""
    target = pathlib.Path(args.target)
    if (target / "manifest.json").exists():
        from . import report

        return report.run_command(args, "refs")
    if args.positions is not None and args.positions < 1:
        print("error: --positions must be at least 1")
        return 2
    positions = 32 if args.positions is None else args.positions
    print(f"eval refs {args.target}: prompt set {args.prompts}, {positions} positions per prompt")
    try:
        folder, meta, built = refs(args.target, revision=args.revision, prompt_set=args.prompts, positions=positions,
                                   root=args.store)
    except (RefsError, subprocess.TimeoutExpired, OSError) as exc:
        print(f"error: {exc}")
        return 2
    settings = meta["settings"]
    print(f"{'built' if built else 'cached'}: {folder} ({len(meta['prompts'])} prompts, {settings['device']}, "
          f"{settings['activations']} activations, matmul check {settings['tf32']['matmul_error']:.1e})")
    return 0
