"""The compiler's `soliton` subcommands, registered under the `soliton.commands` entry points (compiler/pyproject.toml):
`soliton author`, `soliton trace` and `soliton lower` (stages 1–3 of 02-workflow.md) and `soliton models`."""
import argparse
import dataclasses
import json
import os
import pathlib
import re
import sys

REVISION = re.compile(r"[0-9a-f]{40}")


def hub_cache():
    """The Hugging Face hub cache, as huggingface_hub finds it: HF_HUB_CACHE (or its older name), else HF_HOME/hub,
    else $XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub."""
    if cache := os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return pathlib.Path(cache).expanduser()
    home = os.environ.get("HF_HOME") or pathlib.Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    return pathlib.Path(home).expanduser() / "hub"


def checkpoint_directory(ref):
    """A checkpoint reference as a directory: a path, or a Hugging Face repo id in the local cache, optionally as
    repo@revision (a commit, or a branch or tag the cache has a ref for). Without a revision: the main ref, or the
    cache's only snapshot."""
    path = pathlib.Path(ref).expanduser()
    if path.is_dir():
        return path
    repo_id, _, revision = ref.partition("@")
    repo = hub_cache() / f"models--{repo_id.replace('/', '--')}"
    snapshots = sorted(p.name for p in (repo / "snapshots").iterdir()) if (repo / "snapshots").is_dir() else []
    if "/" not in repo_id or not snapshots:
        raise FileNotFoundError(f"{ref} is neither a directory nor a repo in the Hugging Face cache ({hub_cache()}); "
                                "download the checkpoint first")
    if revision and not REVISION.fullmatch(revision):
        named = repo / "refs" / revision
        revision = named.read_text().strip() if named.is_file() else revision
    elif not revision:
        main = repo / "refs" / "main"
        if main.is_file():
            revision = main.read_text().strip()
        elif len(snapshots) == 1:
            revision = snapshots[0]
        else:
            raise FileNotFoundError(f"{repo_id}: the cache holds snapshots {', '.join(snapshots)} and no main ref; "
                                    f"name one as {repo_id}@<revision>")
    if revision not in snapshots:
        raise FileNotFoundError(f"{repo_id}: no snapshot {revision} in the cache (it has {', '.join(snapshots)})")
    return repo / "snapshots" / revision


def add_author(subparsers):
    p = subparsers.add_parser("author", help="check a checkpoint against its model package and write authored/")
    p.add_argument("checkpoint", help="a checkpoint directory, or a Hugging Face repo id (repo or repo@revision) in "
                                      "the local cache")
    p.add_argument("-w", "--work", type=pathlib.Path, required=True, help="the conversion's workspace directory")
    p.set_defaults(handler=author)


def author(args):
    from soliton import authoring, models  # noqa: F401  (importing models registers every family)

    try:
        spec = authoring.write_authored(checkpoint_directory(args.checkpoint), args.work)
    except (OSError, ValueError, authoring.UnknownFamily, authoring.GuardError) as e:
        print(f"soliton author: {e}", file=sys.stderr)
        return 1
    for c in spec.components:
        entries = ", ".join(f"{e.name}(S={e.seq_len})" for e in c.entry_points)
        print(f"{spec.family}: component {c.name}, {c.dims['layers']} layers, {entries}; "
              f"states {', '.join(s.kind for s in c.states)}")
    print(f"guards passed: {', '.join(spec.guards)}")
    print(f"overrides: {', '.join(o['name'] for o in spec.overrides) or 'none'}; markers: "
          f"{', '.join(m['composite'] for m in spec.markers) or 'none'}; modes: {', '.join(spec.fidelity_modes)}")
    print(f"wrote {args.work / 'authored'}")
    return 0


def shape(text):
    """ENTRY=S or ENTRY=S,T (for example decode=1,8192 or head=1) as (entry, S, T)."""
    entry, _, dims = text.partition("=")
    try:
        numbers = [int(d) for d in dims.split(",")]
    except ValueError:
        numbers = []
    if not entry or len(numbers) not in (1, 2) or min(numbers) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not ENTRY=S or ENTRY=S,T")
    return entry, numbers[0], numbers[1] if len(numbers) == 2 else None


def add_trace(subparsers):
    p = subparsers.add_parser("trace", help="trace the authored model into traced/: block templates per entry point "
                                            "and shape, the head, the weight index and goldens")
    p.add_argument("checkpoint", help="the checkpoint authored into the workspace (a directory or a cached repo id)")
    p.add_argument("-w", "--work", type=pathlib.Path, required=True, help="the conversion's workspace directory")
    p.add_argument("--shape", type=shape, action="append", metavar="ENTRY=S[,T]",
                   help="trace this entry point at this shape instead of the spec's (repeatable)")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="the device MLX traces on")
    p.add_argument("--no-check", action="store_true", help="skip replaying each template and the head against MLX")
    p.set_defaults(handler=trace)


def trace(args):
    from soliton import models  # noqa: F401
    from soliton.trace import stage

    try:
        stage.trace(checkpoint_directory(args.checkpoint), args.work, args.shape, args.device, not args.no_check)
    except (OSError, ValueError, LookupError, RuntimeError) as e:
        print(f"soliton trace: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.work / 'traced'}")
    return 0


def add_lower(subparsers):
    p = subparsers.add_parser("lower", help="lower the traced modules into lowered/: the passes, the partition into "
                                            "segments, head shards and step programs, the device's precision, and "
                                            "the back end's packages")
    p.add_argument("work", type=pathlib.Path, help="the conversion's workspace directory")
    p.add_argument("--mode", choices=["exact", "fp16"], default="exact", help="the fidelity mode of the weights")
    p.add_argument("--head-shards", type=int, default=4,
                   help="vocabulary shards of the LM head (default 4, the fastest of 4, 8 and 16 on M5: EXP-0022)")
    p.add_argument("--periods", type=int, default=1, help="schedule periods per segment function (default 1)")
    p.add_argument("--backend", choices=["coreml", "none"], default="coreml",
                   help="the back end whose packages and compiled models lowered/ holds (default coreml; none: the "
                        "IR alone)")
    p.add_argument("--checkpoint", help="the checkpoint the workspace was authored from, whose weights the back end "
                                        "reads (default: the source authored/spec.json names)")
    p.set_defaults(handler=lower)


def weight_store(work, checkpoint=None):
    """The weight store of the checkpoint the workspace was authored from: `checkpoint`, or the source that
    authored/spec.json names (a Hugging Face cache repo at its revision, or a directory). ValueError unless its spec is
    still the authored one, as soliton trace checks."""
    from soliton import authoring, ir, models  # noqa: F401  (importing models registers every family)

    authored = pathlib.Path(work) / "authored" / "spec.json"
    if not authored.is_file():
        raise FileNotFoundError(f"{authored} is missing: run soliton author first")
    if checkpoint is None:
        source = json.loads(authored.read_text())["source"]
        checkpoint = f"{source['repo']}@{source['revision']}" if source.get("revision") else source["repo"]
    directory = checkpoint_directory(checkpoint)
    spec = authoring.author(directory)
    if authored.read_text() != spec.dumps():
        raise ValueError(f"{directory} is not the checkpoint {authored} was authored from, or its spec has changed: "
                         "re-run soliton author and soliton trace")
    return ir.WeightStore(directory, spec.quantization or {})


def coreml_backend(work, checkpoint=None):
    """stage.lower's back end: P11's packages in lowered/coreml/, each package's weights bound from the checkpoint and
    held to the content hash the trace recorded (the spec pins the checkpoint's path and config, not its bytes)."""
    from soliton.backends import coreml
    from soliton.lower import weights as P5

    def write(directory, modules):
        store, hashes = weight_store(work, checkpoint), {}

        def bind(module, ids):
            refs = [w for w in module.weights if w.id in ids]
            for w in refs:
                if w.path not in hashes:
                    hashes[w.path] = store.content_hash(w.path)
                if hashes[w.path] != w.content_hash:
                    raise ValueError(f"{w.path}: the checkpoint's bytes are not the ones traced (its content hash "
                                     "differs); re-run soliton author and soliton trace")
            return P5.bind(dataclasses.replace(module, weights=refs), store)
        coreml.build(modules, directory / "coreml", bind)
    return write


def lower(args):
    from soliton import authoring
    from soliton.lower import stage

    if args.head_shards < 1 or args.periods < 1:
        print("soliton lower: --head-shards and --periods take a positive number", file=sys.stderr)
        return 2
    try:
        backend = coreml_backend(args.work, args.checkpoint) if args.backend == "coreml" else None
        stage.lower(args.work, args.mode, args.head_shards, args.periods, backend=backend)
    except (OSError, ValueError, LookupError, authoring.UnknownFamily, authoring.GuardError) as e:
        print(f"soliton lower: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.work / 'lowered'}")
    return 0


def add_models(subparsers):
    p = subparsers.add_parser("models", help="list the model packages and what each supports")
    p.set_defaults(handler=list_models)


def list_models(args):
    from soliton import authoring, models  # noqa: F401

    for f in authoring.families():
        print(f"{f.name}: model_type {', '.join(f.model_types)}; MLX definition {f.mlx_module}; "
              f"{len(f.overrides)} overrides, {len(f.markers)} markers, {len(f.all_guards())} guards")
        for checkpoint, entries, modes, status in f.support:
            print(f"  {checkpoint}: {entries}; {modes}; {status}")
    return 0
