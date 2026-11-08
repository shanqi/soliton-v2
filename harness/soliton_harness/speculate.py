"""`soliton speculate`: token streams of the runtime's speculative driver (ADR-042, ADR-048), recorded for the
speculative exactness oracle (`soliton eval oracles <bundle> --speculative STREAMS --tie-margin M`, ADR-046).

A greedy speculative session of the bundle (the Swift runtime's ABI 2, through soliton_runtime.binding) generates from
each prompt, and the streams are written as a soliton-token-streams v1 file, one file per drafter:

- `mtp`: the bundle's drafter component, which its `speculative` pipeline names (the MTP head, ADR-045);
- `plain`: the caller's drafts are plain decode's own continuation of the prompt, so that every draft is accepted
  until the speculative stream parts from plain decode's (a check of the driver's acceptance path);
- `miss`: the caller's drafts each differ from plain decode's token there, so that a step accepts none and rolls back
  (a check of the rollback).

`plain` and `miss` read plain decode's continuation from a session of their own (the autoregressive driver, asked for
by name) before the speculative session runs; the streams the oracle judges are the speculative ones only, and the
oracle runs plain decode itself. The prompts are the pinned content set's main split (`content-v1`), each rendered by
the bundle's tokenizer as `content_prompts.tokens` renders it and the oracle checks, or prompts given as ids in a JSON
file (`{"prompts": [{"id": ..., "tokens": [...]}]}`). The bundle is read as the oracle's runner reads it (its content
hash, vocabulary, KV capacity, tokenizer and end-of-text ids), and every file is checked against the format, by the
oracle's own check and by the schema, before it is written. Whatever ran is recorded only in the streams: timings and
acceptance go to an optional summary, which is diagnostic.
"""
import argparse
import json
import pathlib
import sys

from . import content_prompts, schemas
from .eval import runner, speculative

DRAFTERS = ("mtp", "plain", "miss")
NAMES = {"mtp": "the bundle's drafter component ({component})", "plain": "plain decode's own continuation (caller)",
         "miss": "a draft that misses plain decode's token (caller)"}
PROMPT_SET = "content-v1"
OFFERED = 15            # the caller's drafts offered a step: the runtime verifies as many as its depth and call allow


class SpeculateError(RuntimeError):
    """A recording that cannot run as asked."""


def given_prompts(path):
    """Prompts given as ids: [(id, ids)] from `{"prompts": [{"id": ..., "tokens": [...]}]}`."""
    try:
        document = json.loads(pathlib.Path(path).read_text())
        out = [(p["id"], [int(t) for t in p["tokens"]]) for p in document["prompts"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SpeculateError(f"{path}: not a prompts file ({{\"prompts\": [{{\"id\", \"tokens\"}}]}}): {exc}") from None
    if not out or any(not ids for _, ids in out) or len({i for i, _ in out}) != len(out):
        raise SpeculateError(f"{path}: the prompts must be non-empty, each with ids, and their ids must not repeat")
    return out


def pinned_prompts(bundle, name=PROMPT_SET):
    """The set's main split, each prompt rendered by the bundle's tokenizer: (revision, [(id, ids)])."""
    tokenizer = bundle.tokenizer()
    return content_prompts.revision(name), [(e["id"], content_prompts.tokens(e, tokenizer, bundle.vocab))
                                            for e in content_prompts.prompts(name, split="main")]


def drafts_for(kind, plain, vocab):
    """The caller's drafts for `kind` ("plain" or "miss") after the tokens a stream holds, from plain decode's
    continuation `plain`: OFFERED of them, of which a step verifies those its depth and its call's rows allow."""
    if kind == "plain":
        return lambda tokens: plain[len(tokens):len(tokens) + OFFERED]
    return lambda tokens: [(t + 1) % vocab for t in plain[len(tokens):len(tokens) + OFFERED]]


def record(bundle_path, prompts, drafters, tokens, *, prompt_set=None, stop_at_eos=False, units="cpu_and_ne",
           depth=0, resident="verify", lib=None, log=print):
    """Each drafter's soliton-token-streams v1 document over `prompts` ([(id, ids)]), and a diagnostic summary."""
    from soliton_runtime import binding

    bundle = runner.Bundle.read(bundle_path)
    if not drafters or any(d not in DRAFTERS for d in drafters) or len(set(drafters)) != len(drafters):
        raise SpeculateError(f"drafters {drafters}: name each of {', '.join(DRAFTERS)} at most once")
    if not 1 <= tokens <= speculative.MAX_TOKENS:
        raise SpeculateError(f"{tokens} tokens: the oracle judges 1 to {speculative.MAX_TOKENS}")
    stop = set(bundle.stop_ids()) if stop_at_eos else set()
    for pid, ids in prompts:
        if bundle.capacity is not None and len(ids) + tokens - 1 > bundle.capacity:
            raise SpeculateError(f"{pid}: {len(ids)} prompt tokens and {tokens} generated pass the KV capacity of "
                                 f"{bundle.capacity}")
        if any(not 0 <= t < bundle.vocab for t in ids):
            raise SpeculateError(f"{pid}: a token outside the bundle's vocabulary of {bundle.vocab}")
    component = bundle.component["name"]
    drafter_component = next((p["components"][1] for p in bundle.manifest.get("pipelines", [])
                              if p.get("driver") == "speculative" and p["components"][0] == component), None)
    if "mtp" in drafters and drafter_component is None:
        raise SpeculateError(f"{bundle_path}: no speculative pipeline names a drafter for {component}, so it has no "
                             "drafter of its own (drafter mtp)")
    documents = {d: {"format": speculative.FORMAT, "format_version": 1, "bundle_hash": bundle.content_hash,
                     "driver": "speculative", "sampling": "greedy", "units": units, "generate_tokens": tokens,
                     "stop_at_eos": stop_at_eos, "prompt_set": prompt_set,
                     "recorder": f"soliton speculate (soliton_harness, runtime C ABI {binding.ABI_VERSION})",
                     "drafter": NAMES[d].format(component=drafter_component), "streams": []} for d in drafters}
    summary = {"bundle": str(bundle_path), "units": units, "depth": depth, "resident": resident, "streams": []}
    with binding.open(bundle_path, units=units, resident=resident, lib=lib) as b:
        for pid, ids in prompts:
            plain = None
            if any(d != "mtp" for d in drafters):
                with b.session(driver="autoregressive") as s:
                    room = (bundle.capacity - len(ids) + 1) if bundle.capacity is not None else tokens + OFFERED
                    plain = s.generate(ids, min(tokens + OFFERED, room), stop=stop, keep_logits=False)[0]
            for d in drafters:
                with b.session(driver="speculative", drafter="bundle" if d == "mtp" else "caller", depth=depth) as s:
                    out = s.generate(ids, tokens, stop=stop, keep_logits=False,
                                     drafts=None if d == "mtp" else drafts_for(d, plain, bundle.vocab))[0]
                    stats = s.stats()
                documents[d]["streams"].append({"prompt_id": pid, "prompt_tokens": list(ids), "tokens": out})
                parted = next((i for i, (a, c) in enumerate(zip(out, plain or [], strict=False)) if a != c), None)
                row = {"drafter": d, "prompt_id": pid, "prompt_tokens": len(ids), "tokens": len(out),
                       "steps": stats["speculative_steps"], "drafted": stats["drafted_tokens"],
                       "accepted": stats["accepted_tokens"], "restores": stats["restores"],
                       "replayed_rows": stats["replayed_rows"], "parts_from_plain_decode_at": parted}
                summary["streams"].append(row)
                log(f"  {d}: {pid}: {len(out)} tokens in {row['steps']} steps, {row['accepted']} of {row['drafted']} "
                    f"drafts accepted" + (f", parts from plain decode at {parted}" if plain is not None else ""))
    for d, document in documents.items():
        error = speculative.check_format(document) or schemas.first_error(speculative.FORMAT, document)
        if error is not None:
            raise SpeculateError(f"the {d} streams break the {speculative.FORMAT} v1 format: {error}")
    return documents, summary


def add_command(subparsers):
    """Register `soliton speculate <bundle>`."""
    p = subparsers.add_parser("speculate", help="record the speculative driver's token streams for the speculative "
                                                "exactness oracle")
    p.add_argument("bundle", type=pathlib.Path, help="a bundle with a verify program (….soliton)")
    p.add_argument("--drafter", action="append", choices=DRAFTERS, required=True,
                   help="mtp: the bundle's drafter; plain: plain decode's continuation as drafts; miss: drafts that "
                        "miss it (repeatable; with several, -o holds {drafter})")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompts", choices=content_prompts.names(), default=PROMPT_SET,
                       help=f"the content set whose main split the streams hold (default: {PROMPT_SET})")
    group.add_argument("--prompt-file", type=pathlib.Path,
                       help='prompts given as ids: {"prompts": [{"id": ..., "tokens": [...]}]}')
    p.add_argument("--tokens", type=speculative.stream_tokens, default=speculative.MAX_TOKENS,
                   help=f"tokens each generation is asked for (default: {speculative.MAX_TOKENS})")
    p.add_argument("--stop-at-eos", action="store_true", help="stop at the bundle's end-of-text ids")
    p.add_argument("--depth", type=int, default=0, help="drafts a step verifies at most (default: the runtime's, 3)")
    p.add_argument("--units", choices=speculative.UNITS, default="cpu_and_ne",
                   help="Core ML compute units (default: cpu_and_ne)")
    p.add_argument("--resident", choices=("verify", "verify_decode"), default="verify",
                   help="the functions a speculative session holds between steps (default: verify)")
    p.add_argument("-o", "--out", required=True, help="the streams file; with several drafters, a path with {drafter}")
    p.add_argument("--summary", type=pathlib.Path, help="a diagnostic summary (acceptance, steps), JSON")
    p.set_defaults(handler=run_command)


def run_command(args):
    if len(args.drafter) > 1 and "{drafter}" not in args.out:
        print("soliton speculate: with several drafters, -o must hold {drafter}", file=sys.stderr)
        return 2
    try:
        if args.prompt_file is not None:
            prompt_set, prompts = None, given_prompts(args.prompt_file)
        else:
            prompt_set, prompts = pinned_prompts(runner.Bundle.read(args.bundle), args.prompts)
        documents, summary = record(args.bundle, prompts, args.drafter, args.tokens, prompt_set=prompt_set,
                                    stop_at_eos=args.stop_at_eos, units=args.units, depth=args.depth,
                                    resident=args.resident, log=lambda line: print(line, file=sys.stderr))
    except (SpeculateError, runner.RunError, content_prompts.PromptSetError) as exc:
        print(f"soliton speculate: {exc}", file=sys.stderr)
        return 1
    except runner.runtime_errors() as exc:
        print(f"soliton speculate: the runtime: {exc}", file=sys.stderr)
        return 1
    for d, document in documents.items():
        path = pathlib.Path(args.out.format(drafter=d))
        path.write_text(json.dumps(document, indent=1) + "\n")
        print(f"wrote {path}: {len(document['streams'])} streams of {document['drafter']}")
    if args.summary is not None:
        args.summary.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="soliton")
    add_command(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["speculate", *(sys.argv[1:] if argv is None else argv)])
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
