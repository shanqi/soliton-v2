"""Stage 4, package (02-workflow.md, 12-bundle.md; ADR-010, ADR-034): a workspace's lowered output as a `.soliton`
bundle directory.

- `components/text/` holds the back end's packages and their compiled forms (hard links to `lowered/coreml/`, copies
  across volumes, so a bundle beside its workspace takes no second copy of the weights), and `components/<name>/` a
  component authored from a checkpoint of its own (ADR-045's `mtp` drafter) its own; `host/embedding/` the
  embedding table as the checkpoint stores it (an affine weight's codes, scales and biases, byte for byte), and
  `host/<name>/` each further table of token rows the spec declares (`host_tables`);
  `tokenizer/` the checkpoint's tokenizer files and chat template; `provenance/` the authored source and spec, the
  toolchain, the device and the calibration statistics palettized weights were weighted by, a checkpoint read from
  a directory named by the directory's name and never by its path on the author's machine; `reports/` the planned
  residency and each weight's encoding; the manifest's sampling defaults come from the checkpoint's
  `generation_config.json`, and its end-of-text ids from there or `config.json`. All of it must still be the
  authored checkpoint's (the digests `authored/source.json` records).
- The manifest's step programs are the lowered step programs (ADR-033), one per entry point and KV capacity
  (`decode_t8192`, `prefill_t8192`), each host op with its attributes (ADR-034), each call a `predict` step whose
  bindings are its ports: a value's binding is its id within its program (prefixed with the program's name), a
  persistent state's its state name (`<name>[<layer>]`, the state entry listing the names), the session's inputs
  `tokens`, `position` and `lengths`. A decode program is the embedding lookups, the stack's program, the head's and
  sampling (the session's sampler, the manifest's defaults, greedy without them); a prefill program stops after the
  stack, so a prompt's last token goes through decode. Decode and head functions load eagerly, prefill functions on
  demand (ADR-031).
- The mtp drafter's programs (`prefill_t<T>`, `extend_t<T>`, `draft_t<T>`) are its component's: the embedding lookup
  makes their token rows (`e`), their hidden rows (`h`) are the driver's to give, and extend and draft end in its
  bare head at their rows and sampling, row by row. Its masks are those of the text's entry points of their rows
  (`verify`, `decode`). Where the text has a verify program, a `speculative` pipeline (ABI 2's driver, ADR-048)
  names the text and its drafter, so that only ABI 2 runtimes read the bundle; and the bundle's fidelity mode leaves
  out every drafter component's encodings (kind `draft` in the spec): a draft's encodings never change the text.
- A drafter that reads the text's KV caches (its lowered states name their `owner`) holds none: its states in the
  manifest name the component whose buffers they are, and the footprint counts them once. One whose head scores
  clusters of tokens (the spec's `cluster_head`) ends in `host.cluster_sample`, which picks a token from the clusters'
  scores, the row and `host/<name>_clusters/`: the table the tokens are scored by and the clusters' token ids, as the
  checkpoint has them.
- A picture encoder's program (kind `encoder` with the spec's `image`, `encode_s<N>` for N patches) begins with
  `host.image_patches`, which makes its inputs from the picture (`picture`, the caller's) and the learned position
  table, stored as the checkpoint has it in `host/<name>_positions/`; it ends with its rows (`h_out`), one a cell, for
  the caller to give the text in place of its placeholder tokens' own. No pipeline names the component: a runtime runs
  its program by itself, and one that does not know the op refuses the bundle.
- A component's compute policy is what its lowered modules record (`lowering.compute_policy`): the Neural Engine
  without one, and `gpu` for an encoder. Its functions are planned, and load, with the units that policy means.
- A bundle is `degraded` when a function is not planned wholly on its component's device (stage 3's residency oracle),
  stage 2's replay checks did not run for a module it was lowered from, or a module does not record its trace, each
  reason named; the writer refuses to write one unless allowed. The planned residency must be the residency of these
  packages (each compiled package's digest).
- `content_hash` covers every file but `reports/bench/`, `reports/verification.json` and Finder's `.DS_Store`, the
  manifest with its hash blanked. A bundle holds directories and regular files only: the hash refuses a symbolic link
  (to a file or a directory) and any other kind of file, which it could not cover, as the readers' hashes do. The
  bundle is built aside and replaces the old one, which must be a bundle, only once whole.
- The lowered modules must be the authored spec's: each records the sha256 of the `authored/spec.json` it was traced
  from (`trace.spec_sha256`) and whether stage 2 replayed it against MLX (`trace.replay`), and the writer refuses
  modules traced from another spec; modules that record neither (a workspace traced before they did) make the bundle
  degraded."""
import errno
import hashlib
import json
import os
import pathlib
import shutil
import struct

from soliton import ir

FORMAT = "soliton-bundle"
RESIDENCY = "soliton-residency"
COMPONENT = "text"
DRAFT = "draft"              # the spec's kind for a drafter component, whose encodings never change the text
MIN_OS = {"macOS": "27.0.1"}                                    # ADR-030
UNHASHED = ("reports/verification.json",)
CHUNK = 1 << 24
EMBEDDING = "host/embedding"
ENGINES = {"ne": "neural_engine", "gpu": "gpu", "cpu": "cpu"}      # the device a component's compute policy means
PICTURE = {"hidden": "h", "position_rows": "position_rows", "cos": "cos", "sin": "sin", "key_mask": "key_mask"}
CLUSTERS = ("cluster_scores_0", "cluster_rows_0")    # what a drafter's one block gives the host to pick a token by
STEP_FIELDS = {"host.rope_tables": lambda op, entry: {"partial_dims": op.attrs["dims"]},
               "host.make_mask": lambda op, entry: {"kind": mask_kind(op, entry)},
               "host.kv_store": lambda op, entry: {"pattern": "readonly_io"}}


def mask_kind(op, entry):
    """The kind of mask a step program of `entry` makes: a drafter's are those of the text's entries of their rows."""
    return entry if entry not in ("extend", "draft") else "decode" if op.attrs["chunk"] == 1 else "verify"


class BundleError(ValueError):
    """A workspace or input the bundle writer cannot package, with the reason."""


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _files(root):
    """A tree's files in path order, as (relative path, path), without Finder's `.DS_Store`."""
    root = pathlib.Path(root)
    return [(p.relative_to(root).as_posix(), p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != ".DS_Store"]


def tree_digest(root):
    """sha256 over each file's path and digest in path order: a compiled package's identity in a residency file."""
    lines = "".join(f"{rel}\t{file_digest(p)}\n" for rel, p in _files(root))
    return "sha256:" + hashlib.sha256(lines.encode()).hexdigest()


def bundle_files(root):
    """A bundle's files as (relative path, path), in path order (part by part, as pathlib orders paths), without
    Finder's `.DS_Store`. BundleError for a symbolic link, to a file or a directory, and for anything else that is
    neither a directory nor a regular file: a hash of the bundle's files would not cover what a reader finds there."""
    root, found = pathlib.Path(root), []

    def walk(directory, parts):
        with os.scandir(directory) as entries:
            for entry in entries:
                rel = (*parts, entry.name)
                if entry.is_symlink():
                    raise BundleError(f"{root}: {'/'.join(rel)} is a symbolic link; a bundle holds only directories "
                                      "and regular files")
                if entry.is_dir(follow_symlinks=False):
                    walk(entry.path, rel)
                elif not entry.is_file(follow_symlinks=False):
                    raise BundleError(f"{root}: {'/'.join(rel)} is neither a directory nor a regular file")
                elif entry.name != ".DS_Store":
                    found.append((rel, pathlib.Path(entry.path)))

    walk(root, ())
    return [("/".join(rel), path) for rel, path in sorted(found)]


def content_hash(root):
    """sha256 over each hashed file's path and digest in path order; the manifest's with its `content_hash` blanked.
    BundleError for a bundle that holds anything but directories and regular files (bundle_files)."""
    lines = []
    for rel, path in bundle_files(root):
        if rel in UNHASHED or rel.startswith("reports/bench/"):
            continue
        if rel == "manifest.json":
            manifest = {**json.loads(path.read_text()), "content_hash": ""}
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        else:
            digest = file_digest(path)
        lines.append(f"{rel}\t{digest}\n")
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.copy2(src, dst)


def shared_repo(repo, revision):
    """A checkpoint's `repo` as a bundle records it: a Hugging Face repo id as it is (it has a revision), and a
    directory given by a relative path too; a directory given by an absolute path by its name alone. A bundle is made
    to be shared, and that path says where its author keeps files. The workspace keeps the path, which the later
    stages read; whoever evaluates such a bundle names its checkpoint (`soliton eval --reference`, `soliton bench
    --checkpoint`)."""
    path = pathlib.PurePath(repo)
    return (path.name or "checkpoint") if revision is None and path.is_absolute() else repo


def _shared(text):
    """An authored record's text (spec.json, source.json) for a bundle's provenance: every checkpoint source in it
    named as shared_repo names it, the text otherwise byte for byte."""
    def sources(node):
        if isinstance(node, dict):
            if isinstance(node.get("repo"), str) and "revision" in node:
                yield node["repo"], node["revision"]
            for value in node.values():
                yield from sources(value)
        elif isinstance(node, list):
            for value in node:
                yield from sources(value)

    for repo, revision in sorted(set(sources(json.loads(text))), key=lambda s: -len(s[0])):
        named = shared_repo(repo, revision)
        for ascii_only in (True, False):
            text = text.replace(json.dumps(repo, ensure_ascii=ascii_only), json.dumps(named, ensure_ascii=ascii_only))
    return text


def _authored(source, path):
    """ValueError unless the checkpoint file at `path` is the one `authored/source.json` records."""
    want = source.get("files", {}).get(path.name, {}).get("sha256")
    if want is None or want.removeprefix("sha256:") != file_digest(path):
        raise BundleError(f"{path} is not the file the workspace was authored from: re-run soliton author, trace and "
                          "lower")


def _sampling(source, directory):
    """The authored checkpoint's sampling defaults (generation_config.json's temperature, top_p and top_k), or None;
    a generation config added, changed or removed since authoring is refused."""
    path = pathlib.Path(directory) / "generation_config.json"
    recorded = path.name in source.get("files", {})
    if not recorded and not path.exists():
        return None
    if not recorded or not path.exists():
        raise BundleError(f"{path} was {'added' if path.exists() else 'removed'} after the workspace was authored: "
                          "re-run soliton author, trace and lower")
    _authored(source, path)
    config = json.loads(path.read_text())
    return {k: config[k] for k in ("temperature", "top_p", "top_k") if config.get(k) is not None} or None


def _eos_ids(source, directory):
    """The checkpoint's end-of-text ids, which generation stops at beside the tokenizer's end token, as mlx-lm's
    `load` takes them: config.json's top-level `eos_token_id`, replaced by generation_config.json's where that names
    one (a non-empty value); [] without either. (mlx-lm falls back to a model module's tokenizer defaults where
    neither names any; qwen3_5 has none.) Each file read must be the authored one."""
    ids = []
    for name in ("config.json", "generation_config.json"):
        path = pathlib.Path(directory) / name
        if path.exists():
            _authored(source, path)
            found = json.loads(path.read_text()).get("eos_token_id")
            if found or found is not None and name == "config.json":
                ids = [found] if isinstance(found, int) else list(found)
    return sorted(set(ids))


def _embedding(store, parameter, directory, source, beside=()):
    """The parameter's tensors as stored, byte for byte, in `embedding.safetensors`, with its format in
    `embedding.json`, and the tensors `beside` it, which that file names too (`beside`). Returns (the bytes of tensor
    data, its format)."""
    if missing := [p for p in (parameter, *beside) if p not in store.tensors]:
        raise BundleError(f"the checkpoint has no embedding parameter {missing[0]}")
    base = parameter.removesuffix(".weight")
    own = [n for n in (parameter, f"{base}.scales", f"{base}.biases") if n in store.tensors]
    names = [*own, *beside]
    for file in dict.fromkeys(pathlib.Path(store.tensors[n][0]) for n in names):
        _authored(source, file)
    header, offset = {}, 0
    for name in names:
        _, dtype, shape, start, end = store.tensors[name]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + end - start]}
        offset += end - start
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    directory.mkdir(parents=True)
    with open(directory / "embedding.safetensors", "wb") as out:
        out.write(struct.pack("<Q", len(encoded)) + encoded)
        for name in names:
            file, _, _, start, end = store.tensors[name]
            with open(file, "rb") as f:
                f.seek(start)
                for at in range(start, end, CHUNK):
                    out.write(f.read(min(CHUNK, end - at)))
    fmt = store.source_format(parameter)
    (directory / "embedding.json").write_text(json.dumps(
        {"parameter": parameter, "format": fmt, "tensors": own, **({"beside": list(beside)} if beside else {}),
         "content_hash": store.content_hash(parameter)},
        indent=2) + "\n")
    return offset, fmt


ROW_BINDINGS = {"hidden": "h", "embeddings": "e"}


def _tables(spec):
    """The tables of token rows the text's programs look up: those the spec declares, or the embedding table alone, as
    the checkpoint has it (`rows` None: whichever rows a program takes, see _lookups). The rows of role `hidden` come
    from `host/embedding`, the pipelines' embedding; another table has a directory of its name."""
    declared = spec.get("host_tables") or []
    if not declared:
        return [{"rows": None, "path": EMBEDDING}]
    if [t["rows"] for t in declared].count("hidden") != 1:
        raise BundleError("the spec's host tables must hold the token rows (role hidden) once")
    return [{**t, "path": EMBEDDING if t["rows"] == "hidden" else f"host/{t['name']}"} for t in declared]


def _lookups(program, tables):
    """The embedding lookups that make the program's token rows from the session's tokens, and the bindings of the rows
    by role. Without declared tables, one: its hidden rows (`h`), or its `embeddings` (`e`) where it has them (the mtp
    drafter's, whose hidden rows are the driver's). A declared table of role `hidden` makes the hidden rows, and a
    stack that reads its token rows again further up has them as `embeddings`: the same rows, one binding. A table
    with `columns` makes each block's rows of its role, `<role>_<L>`, from that block's columns. The first lookup
    makes the program's own rows, whose shape gives a prefill its chunk."""
    args, values = {p.role: p.value for p in program.args}, program.value_map()
    steps, bound = [], dict(ROW_BINDINGS)

    def lookup(role, out, table, columns=None):
        v = values[args[role]]
        scale = table.get("scale", 1.0)
        attrs = {"table": table["path"], "format": table["format"], "shape": list(v.shape), "layout": v.layout,
                 "dtype": v.dtype, **({"scale": scale} if scale != 1.0 else {}),
                 **({"columns": columns} if columns else {}),
                 **({"placeholders": table["placeholders"]} if table.get("placeholders") else {})}
        plain = table["path"] == EMBEDDING and not {"scale", "columns", "placeholders"} & set(attrs)
        steps.append({"op": "host.embedding_lookup", "in": "tokens", "out": out,
                      **({} if plain else {"table": table["path"]}), "attrs": attrs})

    for table in tables:
        rows, width = table["rows"], table.get("columns")
        if rows is None:
            rows = "embeddings" if "embeddings" in args else "hidden"
        elif rows == "hidden":
            bound["embeddings"] = bound["hidden"]
        if width is None:
            lookup(rows, bound.get(rows, rows), table)
            continue
        blocks = sorted(int(r.rpartition("_")[2]) for r in args if r.rpartition("_")[0] == rows)
        if not blocks:
            raise BundleError(f"{program.name} takes no {rows}, which the spec's host table {table['name']} makes")
        for L in blocks:
            lookup(f"{rows}_{L}", f"{rows}_{L}", table, [L * width, (L + 1) * width])
    return steps, bound


def policy_of(modules):
    """The compute policy a component's lowered modules record: `ne` without one. ValueError when they differ."""
    found = {m.metadata.get("lowering", {}).get("compute_policy", "ne") for m in modules}
    if len(found) != 1:
        raise BundleError(f"a component's modules record the compute policies {' and '.join(sorted(found))}")
    return found.pop()


def _pictures(component, store, partial, source):
    """The host's step that makes an encoder's inputs from a picture (the spec's `image`), with its table of learned
    positions written to `host/<name>_positions/`, and the bytes of that table."""
    image = component["image"]
    path = f"host/{component['name']}_positions"
    size, fmt = _embedding(store, image["positions"], partial / path, source)
    attrs = {"table": path, "format": fmt, "patch": image["patch"], "cell": image["cell"],
             "patches": image["patches"], "dims": image["rotary_dims"], "base": image["rotary_base"], "dtype": "fp16"}
    return {"op": "host.image_patches", "table": path, "in": "picture", "out": list(PICTURE.values()),
            "attrs": attrs}, size


def _clusters(component, store, partial, source):
    """The host's step that picks a token from a drafter's cluster scores (the spec's `cluster_head`), with the table
    its tokens are scored by and the clusters' token ids written to `host/<name>_clusters/`, and their bytes."""
    head = component["cluster_head"]
    path = f"host/{component['name']}_clusters"
    size, fmt = _embedding(store, head["parameter"], partial / path, source, (head["ordering"],))
    return {"op": "host.cluster_sample", "table": path, "in": list(CLUSTERS), "out": "next_token",
            "attrs": {"clusters": head["clusters"], "top": head["top"], "format": fmt}}, size


def _binder(program, prefix, rows, hidden_out="h_out"):
    """A program's value id → its binding: a state's name, the token and hidden rows as `rows` binds their roles, the
    session's inputs and each block's own rows by role, the rest its id prefixed with the program's name."""
    named = {}
    for p in program.args:
        named[p.value] = p.state or rows.get(p.role, p.role)
    for p in program.results:
        named[p.value] = p.state or {"hidden_out": hidden_out}.get(p.role, p.role)
    return lambda vid: named.get(vid, f"{prefix}:{vid}")


def _steps(module, entry, calls, index, bind):
    """The manifest's steps for the module's step program: a host op with its attributes, a call as `predict`."""
    program, steps = module.functions[0], []
    values = program.value_map()
    predicts = iter(calls)
    for op in program.ops:
        if any(values[o].const is not None for o in op.operands):
            raise BundleError(f"{program.name}: op {op.id} ({op.kind}) reads a constant, which a manifest cannot hold")
        if op.kind == "host.predict":
            call = next(predicts)
            desc = index["packages"][call["package"]]["functions"][call["function"]]
            args = dict(zip(desc["args"], op.operands, strict=True))
            results = dict(zip(desc["results"], op.results, strict=True))
            steps.append({"op": "predict", "function": f"{call['package']}.{call['function']}",
                          "in": {n: bind(args[n]) for n in desc["inputs"]},
                          **({"states": [bind(args[n]) for n in desc["states"]]} if desc["states"] else {}),
                          "out": {n: bind(results[n]) for n in desc["outputs"]}})
            continue
        step = {"op": op.kind, **STEP_FIELDS.get(op.kind, lambda op, entry: {})(op, entry)}
        if op.operands:
            step["in"] = [bind(o) for o in op.operands]
        if op.results:
            step["out"] = [bind(r) for r in op.results]
        steps.append({**step, "attrs": op.attrs})
    return steps


def _io(f, names, ports):
    """[{name, shape, dtype, role}] for the named ports of function f, in the model's order."""
    by_name = dict(zip(names, ports, strict=True))
    values = f.value_map()
    return lambda wanted: [{"name": n, "shape": list(values[by_name[n].value].shape),
                            "dtype": values[by_name[n].value].dtype, "role": by_name[n].role} for n in wanted]


def _states(modules):
    """The component's states by kind and shape, from the lowered modules' declarations: the layers, the bindings'
    names, the KV caches' capacities (their last axis, ADR-034), the recurrent states' scales, one number when every
    layer has the same, and how they decay: `two_part` when P8b held each recurrent state as two halves (the modules'
    `lowering` record; ADR-052), else `plain`. Its modules lowered one way or the other alike, or ValueError."""
    decays = {m.metadata.get("lowering", {}).get("decay", "plain") for m in modules.values()
              if any(s.kind == "recurrent" for s in m.states)}
    if len(decays) > 1:
        raise ValueError(f"the component's modules hold their recurrent states as {' and '.join(sorted(decays))}: "
                         "lower them all with one --decay")
    kinds, buckets = {}, set()
    for module in modules.values():
        capacity = module.metadata.get("trace", {}).get("capacity")
        for s in module.states:
            if s.capacity == "bucketed":
                buckets.add(capacity)
            name, _, layer = s.name.partition("[")
            shape = (*s.shape[:-1], "T") if s.capacity == "bucketed" else tuple(s.shape)
            kind = kinds.setdefault((s.kind, shape), {"layers": {}, "names": {}, "decl": s})
            kind["layers"].setdefault(int(layer.rstrip("]")), s.scale)
            kind["names"][name] = None
    out = []
    for (kind, shape), found in sorted(kinds.items(), key=lambda k: (k[0][0], min(k[1]["layers"]))):
        s, layers = found["decl"], sorted(found["layers"])
        entry = {"kind": kind, "layers": layers, "shape_per_layer": list(shape), "dtype": s.dtype,
                 "names": list(found["names"]), **({"owner": s.owner} if s.owner is not None else {})}
        if kind == "kv":
            entry.update(buckets=sorted(b for b in buckets if b is not None), pattern="readonly_io")
        else:
            entry["update"] = "overwrite"
        if kind == "recurrent":
            scales = [found["layers"][layer] for layer in layers]
            entry.update(decay=next(iter(decays), "plain"),
                         scale=scales[0] if len(set(scales)) == 1 else scales)
        out.append(entry)
    return out


def _footprint(modules, embedding_bytes, weights_bytes):
    sizes = {"fp16": 2, "bf16": 2, "fp32": 4, "int8": 1}
    per_token = fixed = 0
    for s in {(component_of(module), s.name): s for module in modules.values() for s in module.states
              if s.owner is None}.values():                                     # a borrowed one is its owner's to count
        elements = 1
        for d in (s.shape[:-1] if s.capacity == "bucketed" else s.shape):
            elements *= d
        if s.capacity == "bucketed":
            per_token += elements * sizes[s.dtype]
        else:
            fixed += elements * sizes[s.dtype]
    return {"weights_bytes": weights_bytes, "host_bytes": embedding_bytes, "state_bytes_per_token": per_token,
            "fixed_state_bytes": fixed}


def _mode(encodings, lowering=None):
    """The bundle's fidelity mode from its weights' target encodings: the one encoding besides `fp16` its weights take
    (`exact`, a palettized encoding or `int8-pc`), `fp16` when every weight is; `mixed` when they take more than one
    besides `fp16` (a lut4-g32 model with an int8-pc head, say), or tables with a scale per output channel
    (`lut4-g16-pc`, two encodings in one), or when the lowering (functions.json's `fidelity`
    record) made weights int8-pc by its int8 selectors, or an encoder's by its bits, in another mode: an fp16 model
    with an int8-pc head has the encodings of an int8-pc one, whose small projections stay fp16 too."""
    kinds = {e["target_encoding"] for e in encodings} - {"fp16"}
    if any(ir.views.lut_scaled(k) for k in kinds) or \
            lowering and (lowering.get("int8") or lowering.get("encoder_bits")) and \
            lowering.get("mode") != "int8-pc" and "int8-pc" in kinds:
        return "mixed"
    return "fp16" if not kinds else kinds.pop() if len(kinds) == 1 else "mixed"


def _package_bytes(path):
    return sum(p.stat().st_size for p in pathlib.Path(path).rglob("*") if p.is_file() and "weights" in p.parts)


LOGITS = frozenset({"decode", "verify", "extend", "draft"})     # entry points whose programs end in a head and sampling


def component_of(module):
    """The spec component a lowered module belongs to (its metadata names any but the main one)."""
    return module.metadata.get("trace", {}).get("component", COMPONENT)


def _lowered(work, key):
    """The lowered module file of a back end key: a main component's file name, or `<component>/<file name>`."""
    return pathlib.Path(work) / "lowered" / (key if "/" in key else f"{COMPONENT}/{key}")


def destination(out):
    """`out`, which must end in `.soliton` and, when it exists, be a bundle: packaging replaces it whole."""
    out = pathlib.Path(out)
    if out.suffix != ".soliton":
        raise BundleError(f"{out}: a bundle's path ends in .soliton")
    if out.exists():
        manifest = out / "manifest.json"
        try:
            ok = json.loads(manifest.read_text()).get("format") == FORMAT
        except (OSError, ValueError):
            ok = False
        if not ok:
            raise BundleError(f"{out} exists and is not a bundle; packaging would replace it")
    return out


def _traces(work, modules):
    """How the lowered modules (by back end key) are bound to the workspace's authored spec and to stage 2's replay
    checks, from what each records of its trace (`trace.spec_sha256`, `trace.replay`), never from traced/ as it is
    now, which a later trace may have replaced: (the modules that record no spec, the replay status). The status is
    `passed` when every module's trace replayed it, `skipped` when any was traced unchecked, None when a module
    records none. BundleError for a module traced from another authored spec than `authored/spec.json` is now."""
    current = "sha256:" + file_digest(pathlib.Path(work) / "authored" / "spec.json")
    recorded = {key: m.metadata.get("trace", {}).get("spec_sha256") for key, m in sorted(modules.items())}
    other = [key for key, digest in recorded.items() if digest is not None and digest != current]
    if other:
        raise BundleError(f"the lowered module {other[0]}" + (f" (and {len(other) - 1} more)" if other[1:] else "") +
                          f" was traced from the authored spec {recorded[other[0]]}, and authored/spec.json has "
                          f"changed since ({current}): re-run soliton trace and soliton lower")
    replays = {m.metadata.get("trace", {}).get("replay") for m in modules.values()}
    replay = "skipped" if "skipped" in replays else None if None in replays else "passed"
    return [key for key, digest in recorded.items() if digest is None], replay


def write(work, out, store, embedding, residency, toolchain, device=None, allow_degraded=False, log=print):
    """The bundle of workspace `work` at `out` (a `.soliton` directory): `store` is the checkpoint's weight store (the
    embedding table, tokenizer and sampling defaults come from its directory), `embedding` the parameter the runtime's
    lookup reads, `residency` a residency file as `soliton placement --plan-all` writes it for these packages,
    `toolchain` and `device` what provenance records. A degraded bundle is refused unless `allow_degraded`. Returns
    the manifest."""
    work, out = pathlib.Path(work), destination(out)
    coreml = work / "lowered" / "coreml"
    if not (coreml / "functions.json").is_file():
        raise BundleError(f"{coreml} holds no back end output: run soliton lower with the Core ML back end first")
    if residency.get("format") != RESIDENCY:
        raise BundleError(f"the residency file is not a {RESIDENCY} file: write it with soliton placement --plan-all")
    planned = residency["packages"]
    index = json.loads((coreml / "functions.json").read_text())
    modules = {f: ir.loads(_lowered(work, f).read_text()) for f in index["calls"]}
    order = sorted({component_of(m) for m in modules.values()}, key=lambda c: (c != COMPONENT, c))
    missing = [f"{p}.{f}" for p, info in index["packages"].items() for f in info["functions"]
               if not planned.get(p, {}).get("functions", {}).get(f)]
    if missing:
        raise BundleError(f"no planned residency for {', '.join(missing[:4])}" +
                          (f" (and {len(missing) - 4} more)" if len(missing) > 4 else ""))
    spec = json.loads((work / "authored" / "spec.json").read_text())
    stale = [c for c in order if c not in {d["name"] for d in spec["components"]}]
    if stale:
        raise BundleError(f"the lowered modules hold component {', '.join(stale)}, which authored/spec.json does not "
                          "declare: re-run soliton trace and soliton lower")
    source = json.loads((work / "authored" / "source.json").read_text())
    unbound, replay = _traces(work, modules)
    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        functions, weights_bytes = {c: [] for c in order}, 0
        for pkg, info in sorted(index["packages"].items()):
            component = component_of(modules[next(iter(info["functions"].values()))["module"]])
            home = partial / "components" / component
            home.mkdir(parents=True, exist_ok=True)
            for name in (info["package"], info["compiled"]):
                shutil.copytree(coreml / name, home / name, copy_function=_link_or_copy)
            if tree_digest(home / info["compiled"]) != planned[pkg].get("compiled_digest"):
                raise BundleError(f"the residency file was planned for another build of {pkg}: re-run soliton "
                                  "placement --plan-all")
            weights_bytes += _package_bytes(home / info["package"])
            tag = file_digest(home / info["package"] / "Manifest.json")[:8]
            for fname, desc in info["functions"].items():
                f = modules[desc["module"]].function(desc["function"])
                io_in = _io(f, desc["args"], f.args)
                io_out = _io(f, desc["results"], f.results)
                entry = {"package": f"components/{component}/{info['package']}", "name": fname,
                         "template": desc["function"], "display_name": f"soliton-{tag}-{component}-{pkg}-{fname}",
                         "load": "on_demand" if fname.startswith("prefill") else "eager",
                         "inputs": io_in(desc["inputs"]), "outputs": io_out(desc["outputs"]),
                         "planned_residency": planned[pkg]["functions"][fname]}
                if desc["states"]:
                    entry["states"] = io_in(desc["states"])
                functions[component].append(entry)
        tables, host_bytes = _tables(spec), 0
        for table in tables:
            size, table["format"] = _embedding(store, table.get("parameter", embedding), partial / table["path"],
                                               source)
            host_bytes += size
        plain = [{**_tables({})[0], "format": next(t["format"] for t in tables if t["path"] == EMBEDDING)}]
        sampling, eos = _sampling(source, store.directory), _eos_ids(source, store.directory)
        tokenizer = partial / "tokenizer"
        tokenizer.mkdir()
        for name in dict.fromkeys([*source.get("host", {}).get("tokenizer", []), source["host"]["chat_template"]]):
            _authored(source, pathlib.Path(store.directory) / name)
            shutil.copy2(pathlib.Path(store.directory) / name, tokenizer / name)
        provenance = partial / "provenance"
        provenance.mkdir()
        for name in ("source.json", "spec.json"):
            (provenance / name).write_text(_shared((work / "authored" / name).read_text()))
        (provenance / "toolchain.json").write_text(json.dumps(toolchain, indent=2, sort_keys=True) + "\n")
        if index.get("calibration"):
            (provenance / "calibration.json").write_text(json.dumps(index["calibration"], indent=2, sort_keys=True)
                                                         + "\n")
        (provenance / "device-profile.json").write_text(json.dumps(device or {}, indent=2, sort_keys=True) + "\n")
        reports = partial / "reports"
        reports.mkdir()
        (reports / "residency.json").write_text(json.dumps(residency, indent=2, sort_keys=True) + "\n")
        encodings = {}
        for m in modules.values():
            component = component_of(m)
            for w in m.weights:
                encodings[w.id if component == COMPONENT else f"{component}/{w.id}"] = {
                    "path": w.path, "source_format": w.source_format, "target_encoding": w.target_encoding,
                    "content_hash": w.content_hash, **({"component": component} if component != COMPONENT else {})}
        (reports / "weights.json").write_text(json.dumps(encodings, indent=2, sort_keys=True) + "\n")
        declared, pictures, picks = {c["name"]: c for c in spec["components"]}, {}, {}
        for c in order:
            own = source.get("components", {}).get(c, source)                  # its checkpoint's files
            if declared[c].get("image"):
                pictures[c], size = _pictures(declared[c], store, partial, own)
                host_bytes += size
            if declared[c].get("cluster_head"):
                picks[c], size = _clusters(declared[c], store, partial, own)
                host_bytes += size
        programs = {c: _programs({f: m for f, m in modules.items() if component_of(m) == c}, index,
                                 tables if c == COMPONENT else plain, pictures.get(c), picks.get(c))
                    for c in order}
        policies = {c: policy_of([m for m in modules.values() if component_of(m) == c]) for c in order}
        ropes = [s["attrs"] for steps in programs[COMPONENT].values() for s in steps if s["op"] == "host.rope_tables"]
        one = len({(r["dims"], r.get("base")) for r in ropes}) == 1 and "base" in ropes[0]
        every = [f for c in order for f in functions[c]]
        reasons = [f"{f['package'].rsplit('/', 1)[-1].removesuffix('.mlpackage')}.{f['name']} is planned "
                   f"{f['planned_residency']}" for c in order for f in functions[c]
                   if f["planned_residency"] != {ENGINES[policies[c]]: 1.0}]
        if unbound:
            reasons.append(f"{len(unbound)} lowered modules ({unbound[0]}, …) do not record the authored spec they "
                           "were traced from (re-run soliton trace and soliton lower)")
        if replay != "passed":
            reasons.append("stage 2's replay checks " + ("were skipped (soliton trace --no-check)" if replay else
                                                         "are not recorded in the lowered modules (re-run soliton "
                                                         "trace and soliton lower)"))
        if reasons and not allow_degraded:
            raise BundleError("the bundle would be degraded: " + "; ".join(reasons[:4]) +
                              (f" (and {len(reasons) - 4} more)" if len(reasons) > 4 else "") +
                              "; package it anyway with --allow-degraded")
        manifest = {
            "format": FORMAT, "format_version": 1, "status": "degraded" if reasons else "converted",
            **({"degraded_reasons": reasons} if reasons else {}),
            "model": {"family": spec["family"],
                      "source": shared_repo(spec["source"]["repo"], spec["source"]["revision"]),
                      "revision": spec["source"]["revision"]},
            "backend": {"kind": "coreml", "min_os": MIN_OS},
            "fidelity": {"mode": _mode([e for e in encodings.values()
                                        if declared[e.get("component", COMPONENT)]["kind"] != DRAFT],
                                       index.get("fidelity")),
                         "encodings": "reports/weights.json"},
            "footprint": _footprint(modules, host_bytes, weights_bytes),
            "components": [{"name": c, "kind": declared[c]["kind"], "compute_policy": policies[c],
                            "dims": {k: v for k, v in declared[c]["dims"].items() if isinstance(v, int)},
                            "states": _states({f: m for f, m in modules.items() if component_of(m) == c}),
                            "functions": functions[c], "step_programs": programs[c]} for c in order],
            "pipelines": _pipelines(ropes[0] if one else None, programs[COMPONENT],
                                    [c for c in order if declared[c]["kind"] == DRAFT]),
            **({"sampling_defaults": sampling} if sampling else {}),
            "eos_token_ids": eos,                       # [] for none, so that a bundle without it is an older one
            "content_hash": ""}
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifest["content_hash"] = content_hash(partial)
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    old = out.with_name(out.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    partial.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    log(f"wrote {out}: {manifest['status']}, {len(every)} functions; step programs "
        + "; ".join(f"{c}: " + ", ".join(f"{k} ({len(v)} steps)" for k, v in programs[c].items()) for c in order))
    return manifest


def _pipelines(rope, text_programs, drafters):
    """The manifest's pipelines: `chat`, the text decoded one token a step (`autoregressive`), and, when the text has
    a verify program and the bundle a drafter component, `speculative` (ABI 2, ADR-048), the text's verify program
    checking the drafter's drafts; a pipeline lists its target first. ABI 1 runtimes refuse the `speculative` driver,
    so a bundle with both is read by ABI 2 runtimes only. `rope` holds the attributes of the text's rotary embedding,
    or is None when its blocks rotate by several: each program's steps name their own."""
    host = {"embedding": "host/embedding",
            **({"rope": {"partial_dims": rope["dims"], "theta": rope["base"]}} if rope else {})}
    out = [{"name": "chat", "driver": "autoregressive", "components": [COMPONENT], "host": host}]
    if any(name.startswith("verify_t") for name in text_programs):
        for d in drafters:
            out.append({"name": "speculative" if len(drafters) == 1 else f"speculative-{d}", "driver": "speculative",
                        "components": [COMPONENT, d], "host": host})
    return out


def _programs(modules, index, tables, picture=None, pick=None):
    """One component's step programs from its lowered modules (by back end key): each stack module's program, after
    the lookups of its token rows in `tables` (or, for a picture encoder, the step `picture` that makes its inputs),
    and, for an entry point whose program gives logits, the head at its
    rows and sampling; or, for a drafter whose head scores clusters of tokens, the host's step `pick` that ends it."""
    heads = {m.metadata["trace"]["seq_len"]: (f, m) for f, m in modules.items()
             if m.metadata["trace"]["entry"] == "head"}
    programs = {}
    for f, m in sorted(modules.items()):
        entry = m.metadata["trace"]["entry"]
        if entry == "head":
            continue
        name = m.entry_name
        if name in programs:
            raise BundleError(f"two modules make step program {name}")
        lookups, bound = ([picture], PICTURE) if picture is not None else _lookups(m.functions[0], tables)
        steps = [*lookups, *_steps(m, entry, index["calls"][f], index, _binder(m.functions[0], name, bound))]
        rows = m.metadata["trace"]["seq_len"]
        if entry in LOGITS and heads:
            if rows not in heads:
                raise BundleError(f"step program {name} gives logits for {rows} rows, and the workspace has no "
                                  f"head lowered at S = {rows}: trace the head at it")
            head = heads[rows]
            steps += _steps(head[1], "head", index["calls"][head[0]], index,
                            _binder(head[1].functions[0], f"{name}.head", {"hidden": "h_out"}))
            steps.append({"op": "host.sample", "in": "logits", "out": "next_token"})
        elif pick is not None:
            steps.append(pick)
        programs[name] = steps
    return programs


def path_problem(bundle, rel):
    """Why a path the manifest names does not stay inside the bundle, or None: it must be a relative path without
    `..`, no part of it a symbolic link, and its resolved path under the bundle's."""
    bundle = pathlib.Path(bundle)
    if not isinstance(rel, str) or not rel:
        return f"no path ({rel!r})"
    parts = pathlib.PurePosixPath(rel).parts
    if rel.startswith("/") or ".." in parts or "\x00" in rel:
        return f"{rel} leaves the bundle"
    path = bundle
    for part in parts:
        path = path / part
        if path.is_symlink():
            return f"{rel} passes the symbolic link {path.relative_to(bundle).as_posix()}"
    if not path.resolve().is_relative_to(bundle.resolve()):
        return f"{rel} leaves the bundle"
    return None


def verify(bundle):
    """The problems of a bundle on disk, as messages: its content hash against its files, anything in it that is
    neither a directory nor a regular file, and every path the manifest names, which must stay inside the bundle and
    exist. A manifest that is not shaped as one is a problem too, never an exception; ValueError or OSError for a
    manifest that cannot be read."""
    bundle = pathlib.Path(bundle)
    problems = []
    manifest = json.loads((bundle / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        return [f"the manifest is a JSON {type(manifest).__name__}, not an object"]
    try:
        if content_hash(bundle) != manifest.get("content_hash"):
            problems.append("content hash differs from the files: the bundle changed after it was written")
    except BundleError as e:
        problems.append(str(e).removeprefix(f"{bundle}: "))

    def items(value, what):
        """The objects of a list field; anything else is a problem."""
        if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
            problems.append(f"{what} is not a list of objects")
            return []
        return value

    def named(where, rel, what, present):
        """A path the manifest names at `where` for `what`: inside the bundle, and there (`present`)."""
        problem = path_problem(bundle, rel)
        if problem is not None:
            problems.append(f"{where}: {problem}")
        elif not present(bundle / rel):
            problems.append(f"{where}: no {what} {rel}")

    fidelity = manifest.get("fidelity")
    if isinstance(fidelity, dict) and "encodings" in fidelity:
        named("the fidelity's encodings", fidelity["encodings"], "file", pathlib.Path.is_file)
    for c in items(manifest.get("components"), "the manifest's components"):
        for f in items(c.get("functions"), f"component {c.get('name')}'s functions"):
            named(f"function {f.get('name')}", f.get("package"), "package", pathlib.Path.is_dir)
        programs = c.get("step_programs")
        steps = [s for p in programs.values() if isinstance(p, list) for s in p] if isinstance(programs, dict) else []
        read = [s["table"] for s in steps if isinstance(s, dict) and isinstance(s.get("table"), str)]
        for table in dict.fromkeys(read):
            named(f"component {c.get('name')}'s lookups", table, "host data", pathlib.Path.is_dir)
    for p in items(manifest.get("pipelines"), "the manifest's pipelines"):
        host = p.get("host")
        if not isinstance(host, dict):
            problems.append(f"pipeline {p.get('name')}: no host data")
            continue
        named(f"pipeline {p.get('name')}", host.get("embedding"), "host data", pathlib.Path.is_dir)
    return problems
