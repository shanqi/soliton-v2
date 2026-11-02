"""Stage 4, package (02-workflow.md, 12-bundle.md; ADR-010, ADR-034): a workspace's lowered output as a `.soliton`
bundle directory.

- `components/text/` holds the back end's packages and their compiled forms (hard links to `lowered/coreml/`, so a
  bundle beside its workspace takes no second copy of the weights); `host/embedding/` the embedding table as the
  checkpoint stores it (an affine weight's codes, scales and biases, byte for byte); `tokenizer/` the checkpoint's
  tokenizer files and chat template; `provenance/` the authored source and spec, the toolchain and the device;
  `reports/` the planned residency and each weight's encoding.
- The manifest's step programs are the lowered step programs (ADR-033), each host op with its attributes (ADR-034),
  each call a `predict` step whose bindings are its ports: a value's binding is its id within its program (prefixed
  with the program's name), a persistent state's its state name, the session's inputs `tokens`, `position` and
  `lengths`. Decode is the embedding lookup, the stack's program, the head's and sampling; prefill stops after the
  stack, so a prompt's last token goes through decode. Decode and head functions load eagerly, prefill functions on
  demand (ADR-031). A function not planned wholly on the Neural Engine makes the bundle `degraded`, naming it (stage
  3's residency oracle, 02-workflow.md).
- `content_hash` covers every file but `reports/bench/` and `reports/verification.json`, the manifest with its hash
  blanked. The bundle is built aside and replaces the old one only once whole."""
import hashlib
import json
import os
import pathlib
import shutil
import struct

from soliton import ir

FORMAT = "soliton-bundle"
COMPONENT = "text"
MIN_OS = {"macOS": "27.0.1"}                                    # ADR-030
UNHASHED = ("reports/verification.json",)
CHUNK = 1 << 24
STEP_FIELDS = {"host.rope_tables": lambda op, entry: {"partial_dims": op.attrs["dims"]},
               "host.make_mask": lambda op, entry: {"kind": entry},
               "host.kv_store": lambda op, entry: {"pattern": "readonly_io"}}


class BundleError(ValueError):
    """A workspace or input the bundle writer cannot package, with the reason."""


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def content_hash(root):
    """sha256 over each hashed file's path and digest in path order; the manifest's with its `content_hash` blanked."""
    root, lines = pathlib.Path(root), []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel in UNHASHED or rel.startswith("reports/bench/"):
            continue
        if rel == "manifest.json":
            manifest = {**json.loads(path.read_text()), "content_hash": ""}
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        else:
            digest = file_digest(path)
        lines.append(f"{rel}\t{digest}\n")
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


def _embedding(store, parameter, directory):
    """The parameter's tensors as stored, byte for byte, in `embedding.safetensors`, with its format in
    `embedding.json`. Returns the bytes of tensor data."""
    base = parameter.removesuffix(".weight")
    names = [n for n in (parameter, f"{base}.scales", f"{base}.biases") if n in store.tensors]
    if parameter not in store.tensors:
        raise BundleError(f"the checkpoint has no embedding parameter {parameter}")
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
    (directory / "embedding.json").write_text(json.dumps(
        {"parameter": parameter, "format": store.source_format(parameter), "tensors": names,
         "content_hash": store.content_hash(parameter)}, indent=2) + "\n")
    return offset


def _lookup(program):
    """The embedding lookup that makes the program's hidden rows from the session's tokens, as it takes them."""
    v = program.value_map()[next(p.value for p in program.args if p.role == "hidden")]
    return {"op": "host.embedding_lookup", "in": "tokens", "out": "h",
            "attrs": {"shape": list(v.shape), "layout": v.layout, "dtype": v.dtype}}


def _binder(program, prefix, hidden="h", hidden_out="h_out"):
    """A program's value id → its binding: a state's name, the session's inputs and the hidden rows by role, the
    rest its id prefixed with the program's name."""
    named = {}
    for p in program.args:
        named[p.value] = p.state or {"hidden": hidden}.get(p.role, p.role)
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
    """The component's states by kind, from the lowered modules' declarations (the KV caches' last axis is the
    capacity, ADR-034)."""
    kinds, buckets = {}, set()
    for module in modules.values():
        capacity = module.metadata.get("trace", {}).get("capacity")
        for s in module.states:
            if s.capacity == "bucketed":
                buckets.add(capacity)
            layer = int(s.name.split("[")[1].rstrip("]"))
            kind = kinds.setdefault(s.kind, {"layers": set(), "decl": s})
            kind["layers"].add(layer)
    out = []
    for kind, found in sorted(kinds.items()):
        s = found["decl"]
        shape = [*s.shape[:-1], "T"] if s.capacity == "bucketed" else list(s.shape)
        entry = {"kind": kind, "layers": sorted(found["layers"]), "shape_per_layer": shape, "dtype": s.dtype}
        if kind == "kv":
            entry.update(buckets=sorted(b for b in buckets if b is not None), pattern="readonly_io")
        else:
            entry["update"] = "overwrite"
        if kind == "recurrent":
            entry.update(decay="plain", scale=s.scale)
        out.append(entry)
    return out


def _footprint(modules, embedding_bytes, weights_bytes):
    sizes = {"fp16": 2, "bf16": 2, "fp32": 4, "int8": 1}
    per_token = fixed = 0
    for s in {s.name: s for module in modules.values() for s in module.states}.values():
        elements = 1
        for d in (s.shape[:-1] if s.capacity == "bucketed" else s.shape):
            elements *= d
        if s.capacity == "bucketed":
            per_token += elements * sizes[s.dtype]
        else:
            fixed += elements * sizes[s.dtype]
    return {"weights_bytes": weights_bytes, "host_bytes": embedding_bytes, "state_bytes_per_token": per_token,
            "fixed_state_bytes": fixed}


def _package_bytes(path):
    return sum(p.stat().st_size for p in pathlib.Path(path).rglob("*") if p.is_file() and "weights" in p.parts)


def write(work, out, store, embedding, residency, toolchain, device=None, sampling=None, log=print):
    """The bundle of workspace `work` at `out` (a `.soliton` directory): `store` is the checkpoint's weight store (the
    embedding table and tokenizer come from its directory), `embedding` the parameter the runtime's lookup reads,
    `residency` {package: {function: {device: share}}} planned for every function, `toolchain` and `device` what
    provenance records, `sampling` the model's sampling defaults. Returns the manifest."""
    work, out = pathlib.Path(work), pathlib.Path(out)
    coreml = work / "lowered" / "coreml"
    if not (coreml / "functions.json").is_file():
        raise BundleError(f"{coreml} holds no back end output: run soliton lower with the Core ML back end first")
    index = json.loads((coreml / "functions.json").read_text())
    modules = {f: ir.loads((work / "lowered" / "text" / f).read_text()) for f in index["calls"]}
    missing = [f"{p}.{f}" for p, info in index["packages"].items() for f in info["functions"]
               if not residency.get(p, {}).get(f)]
    if missing:
        raise BundleError(f"no planned residency for {', '.join(missing[:4])}" +
                          (f" (and {len(missing) - 4} more)" if len(missing) > 4 else ""))
    spec = json.loads((work / "authored" / "spec.json").read_text())
    source = json.loads((work / "authored" / "source.json").read_text())
    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        text = partial / "components" / COMPONENT
        text.mkdir(parents=True)
        functions, weights_bytes = [], 0
        for pkg, info in sorted(index["packages"].items()):
            for name in (info["package"], info["compiled"]):
                shutil.copytree(coreml / name, text / name, copy_function=os.link)
            weights_bytes += _package_bytes(text / info["package"])
            tag = file_digest(next(iter(sorted((text / info["package"]).rglob("Manifest.json")))))[:8]
            for fname, desc in info["functions"].items():
                f = modules[desc["module"]].function(desc["function"])
                io_in = _io(f, desc["args"], f.args)
                io_out = _io(f, desc["results"], f.results)
                entry = {"package": f"components/{COMPONENT}/{info['package']}", "name": fname,
                         "template": desc["function"], "display_name": f"soliton-{tag}-{COMPONENT}-{pkg}-{fname}",
                         "load": "on_demand" if fname.startswith("prefill") else "eager",
                         "inputs": io_in(desc["inputs"]), "outputs": io_out(desc["outputs"]),
                         "planned_residency": residency[pkg][fname]}
                if desc["states"]:
                    entry["states"] = io_in(desc["states"])
                functions.append(entry)
        host_bytes = _embedding(store, embedding, partial / "host" / "embedding")
        tokenizer = partial / "tokenizer"
        tokenizer.mkdir()
        for name in dict.fromkeys([*source.get("host", {}).get("tokenizer", []), source["host"]["chat_template"]]):
            shutil.copy2(pathlib.Path(store.directory) / name, tokenizer / name)
        provenance = partial / "provenance"
        provenance.mkdir()
        for name in ("source.json", "spec.json"):
            shutil.copy2(work / "authored" / name, provenance / name)
        (provenance / "toolchain.json").write_text(json.dumps(toolchain, indent=2, sort_keys=True) + "\n")
        (provenance / "device-profile.json").write_text(json.dumps(device or {}, indent=2, sort_keys=True) + "\n")
        reports = partial / "reports"
        reports.mkdir()
        (reports / "residency.json").write_text(json.dumps(residency, indent=2, sort_keys=True) + "\n")
        encodings = {w.id: {"path": w.path, "source_format": w.source_format, "target_encoding": w.target_encoding,
                            "content_hash": w.content_hash} for m in modules.values() for w in m.weights}
        (reports / "weights.json").write_text(json.dumps(encodings, indent=2, sort_keys=True) + "\n")
        by_entry = {m.metadata["trace"]["entry"]: (f, m) for f, m in modules.items()}
        programs = {}
        if "decode" in by_entry:
            f, m = by_entry["decode"]
            steps = [_lookup(m.functions[0]),
                     *_steps(m, "decode", index["calls"][f], index, _binder(m.functions[0], "decode"))]
            if "head" in by_entry:
                hf, hm = by_entry["head"]
                steps += _steps(hm, "head", index["calls"][hf], index,
                                _binder(hm.functions[0], "head", hidden="h_out"))
                steps.append({"op": "host.sample", "in": "logits", "out": "next_token"})
            programs["decode"] = steps
        if "prefill" in by_entry:
            f, m = by_entry["prefill"]
            programs["prefill"] = [_lookup(m.functions[0]),
                                   *_steps(m, "prefill", index["calls"][f], index,
                                           _binder(m.functions[0], "prefill"))]
        rope = next((s["attrs"] for s in programs.get("decode", []) if s["op"] == "host.rope_tables"), None)
        component = spec["components"][0]
        off = [f"{f['package'].rsplit('/', 1)[-1].removesuffix('.mlpackage')}.{f['name']} is planned "
               f"{f['planned_residency']}" for f in functions if f["planned_residency"] != {"neural_engine": 1.0}]
        manifest = {
            "format": FORMAT, "format_version": 1, "status": "degraded" if off else "converted",
            **({"degraded_reasons": off} if off else {}),
            "model": {"family": spec["family"], "source": spec["source"]["repo"],
                      "revision": spec["source"]["revision"]},
            "backend": {"kind": "coreml", "min_os": MIN_OS},
            "fidelity": {"mode": "exact" if any(w["target_encoding"] == "exact" for w in encodings.values())
                         else "fp16", "encodings": "reports/weights.json"},
            "footprint": _footprint(modules, host_bytes, weights_bytes),
            "components": [{"name": COMPONENT, "kind": "decoder", "compute_policy": "ne",
                            "dims": {k: v for k, v in component["dims"].items() if isinstance(v, int)},
                            "states": _states(modules), "functions": functions, "step_programs": programs}],
            "pipelines": [{"name": "chat", "driver": "autoregressive", "components": [COMPONENT],
                           "host": {"embedding": "host/embedding",
                                    **({"rope": {"partial_dims": rope["dims"], "theta": rope["base"]}} if rope
                                       else {})}}],
            **({"sampling_defaults": sampling} if sampling else {}),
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
    log(f"wrote {out}: {len(functions)} functions; step programs "
        f"{', '.join(f'{k} ({len(v)} steps)' for k, v in programs.items())}")
    return manifest


def verify(bundle):
    """The problems of a bundle on disk, as messages: its content hash against its files, and every path the manifest
    names."""
    bundle = pathlib.Path(bundle)
    problems = []
    manifest = json.loads((bundle / "manifest.json").read_text())
    if content_hash(bundle) != manifest.get("content_hash"):
        problems.append("content hash differs from the files: the bundle changed after it was written")
    for c in manifest["components"]:
        for f in c["functions"]:
            if not (bundle / f["package"]).is_dir():
                problems.append(f"function {f['name']}: no package {f['package']}")
    for p in manifest["pipelines"]:
        if not (bundle / p["host"]["embedding"]).is_dir():
            problems.append(f"pipeline {p['name']}: no host data {p['host']['embedding']}")
    return problems
