"""The compiler's `soliton` subcommands, registered under the `soliton.commands` entry points (compiler/pyproject.toml):
`soliton author` (stage 1 of 02-workflow.md) and `soliton models`."""
import os
import pathlib
import sys


def checkpoint_directory(ref):
    """A checkpoint reference as a directory: a path, or a Hugging Face repo id already in the local cache."""
    path = pathlib.Path(ref).expanduser()
    if path.is_dir():
        return path
    home = pathlib.Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    cache = pathlib.Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()
    repo = cache / f"models--{ref.replace('/', '--')}"
    if "/" in ref and (repo / "refs" / "main").is_file():
        return repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
    raise FileNotFoundError(f"{ref} is neither a directory nor a repo in the Hugging Face cache ({cache}); "
                            "download the checkpoint first")


def add_author(subparsers):
    p = subparsers.add_parser("author", help="check a checkpoint against its model package and write authored/")
    p.add_argument("checkpoint", help="a checkpoint directory, or a Hugging Face repo id in the local cache")
    p.add_argument("-w", "--work", type=pathlib.Path, required=True, help="the conversion's workspace directory")
    p.set_defaults(handler=author)


def author(args):
    from soliton import authoring, models  # noqa: F401  (importing models registers every family)

    try:
        spec = authoring.write_authored(checkpoint_directory(args.checkpoint), args.work)
    except (FileNotFoundError, authoring.UnknownFamily, authoring.GuardError) as e:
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
