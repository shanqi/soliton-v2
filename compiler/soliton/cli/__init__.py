"""The compiler's `soliton` subcommands, registered under the `soliton.commands` entry points (compiler/pyproject.toml):
`soliton author` (stage 1 of 02-workflow.md) and `soliton models`."""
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
