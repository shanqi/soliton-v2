"""The prototype runtime (step 1.7; 11-runtime.md): a bundle's step programs on coremltools, model-agnostic, for first
tokens and parity runs.

- A step program runs in its stages (`stages`), which keep every step after the steps it depends on. A `predict`
  step calls a package's function on the bindings it names, with one MLState for the Core ML states it names, if any,
  which the package's functions share; a host step runs its op on its attributes as the compiler's interpreter does (the
  vocabulary below, each contract-tested against the interpreter's reference). What the prototype does not implement
  (`repeat`, the `state_blend` pattern, scaled decay, named host bindings) is refused at load.
- A session holds the persistent states as host buffers: the KV caches, updated in place by the KV stores, and the
  conv and recurrent states, which a function takes as inputs and returns. In a bundle whose functions hold those as
  Core ML states (one written before states were inputs) they live in the MLStates. It prefills a prompt in chunks of
  its prefill program, then decodes token by token, never interleaving the two (EXP-0035).
- Each function wires its own copy of its weights, apart from its package siblings', and on a 24 GB machine the
  27B's two entry points do not fit together, nor its 16 prefill functions beside anything else (EXP-0036). So a step
  program's run first releases every loaded function but the eager ones it calls. A function loads when first called
  (or when `Session.prepare` readies its program): an eager one (decode) stays loaded until another program runs, and
  one that loads on demand (prefill) is released when the run next calls another function. A prefill runs each stage
  over all of the prompt's chunks before the next stage, so each prefill function loads once per prompt, not once
  per chunk. It runs only the steps its states need (`needed`), as no step reads a prefill's hidden rows.
  Before a function is released, every session on the runtime reads out the states in the MLStates it made; the next
  function to use them writes them into a new MLState of its own.
- A session's position never passes its KV capacity: a prefill or decode step that would is refused before it runs.
- The embedding table is memory-mapped and dequantized one row at a time.
- A prompt may hold placeholder tokens, which a lookup's `placeholders` names: their rows are the caller's (a
  picture's, say), given to `Session.prefill` in the prompt's order, or another token's."""
import collections
import json
import pathlib
import struct
import weakref

import coremltools as ct
import numpy as np

from .bundle import Bundle, BundleError, tables

MASKED = -40000.0                               # the additive mask value of host-built masks, as the interpreter's
UNITS = {"cpu_and_ne": ct.ComputeUnit.CPU_AND_NE, "cpu_only": ct.ComputeUnit.CPU_ONLY}
TENSORS = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I32": np.int32}


def cast(x, dtype):
    """A host op's output in its declared dtype, as the interpreter holds it: fp16 rounded in float32."""
    x = np.asarray(x)
    if dtype == "fp16":
        return x.astype(np.float16).astype(np.float32)
    if dtype in (None, "fp32"):
        return x.astype(np.float32)
    raise BundleError(f"host op output dtype {dtype} is not one the prototype runtime holds")


def _int(x):
    return int(np.asarray(x).reshape(-1)[0])


def _float(x, dtype):
    """A stored tensor as float32 (bf16 as its bit patterns)."""
    if dtype == "BF16":
        return (np.asarray(x, np.uint32) << 16).view(np.float32)
    return np.asarray(x, np.float32)


class EmbeddingTable:
    """A table of the bundle's token rows (`host/embedding`, or one a lookup names), memory-mapped: rows dequantized
    on demand."""

    def __init__(self, directory):
        directory = pathlib.Path(directory)
        described = json.loads((directory / "embedding.json").read_text())
        path = directory / "embedding.safetensors"
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        self.dtypes = {name: h["dtype"] for name, h in header.items()}
        self.tensors = {name: np.memmap(path, TENSORS[h["dtype"]], "r", offset=8 + n + h["data_offsets"][0],
                                        shape=tuple(h["shape"])) for name, h in header.items()}
        self.names, self.format = described["tensors"], described["format"]

    def rows(self, ids):
        """The rows of token ids (S,) as float32 (S, D): MLX's affine codes, LSB-first in uint32 words, times their
        group's scale plus its bias."""
        ids = np.asarray(ids, np.intp)
        if self.format["kind"] != "affine":
            return _float(self.tensors[self.names[0]][ids], self.dtypes[self.names[0]])
        codes, scales, biases = (self.tensors[n][ids] for n in self.names)
        bits, group = self.format["bits"], self.format["group_size"]
        shifts = np.arange(32 // bits, dtype=np.uint32) * bits
        q = (np.asarray(codes, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
        q = q.reshape(len(ids), -1).astype(np.float32)
        return (q * np.repeat(_float(scales, self.dtypes[self.names[1]]), group, -1)
                + np.repeat(_float(biases, self.dtypes[self.names[2]]), group, -1))


# ------------------------------------------------------------------------------------------------- host ops
# Each takes (session, args, attrs) and returns its outputs, as the interpreter's reference (soliton.interp.lowered); a
# lookup also takes the table its step names.

def embedding_lookup(session, args, attrs, table=None, given=None):
    """The token rows (S,), or their `columns` [begin, end), as a BC1S input (1, D, 1, S), each value times `scale` in
    float32. A placeholder that `reads` another token has that one's row; the others take the rows of `given` (n, D)
    in order, as they are, or without it their own."""
    runtime, ids = session.runtime, np.asarray(args[0]).reshape(-1)
    stands = {p["token"]: p.get("reads") for p in attrs.get("placeholders", [])}
    read = np.array([i if stands.get(i) is None else stands[i] for i in ids.tolist()], np.int64)
    rows = (runtime.tables[table] if table else runtime.table).rows(read)
    if attrs.get("columns") is not None:
        rows = rows[:, slice(*attrs["columns"])]
    if attrs.get("scale", 1.0) != 1.0:
        rows = rows * np.float32(attrs["scale"])
    if given is not None:
        at = [j for j, i in enumerate(ids.tolist()) if i in stands and stands[i] is None][:len(given)]
        rows = np.array(rows, np.float32)
        rows[at] = given
    return [cast(rows.T[None, :, None, :], attrs.get("dtype", "fp16"))]


def rope_tables(session, args, attrs):
    """cos and sin (1, 1, dims, S) at offset + 0 … chunk − 1, each half repeated for the rotate-half form, from
    float64; the angles' frequencies come from `base`, or are `inverse_frequencies`."""
    positions = _int(args[0]) + np.arange(attrs["chunk"]) if "chunk" in attrs else np.asarray(args[0])
    dims = attrs["dims"]
    inverse = attrs.get("inverse_frequencies")
    inverse = attrs["base"] ** (-np.arange(0, dims, 2) / dims) if inverse is None else np.asarray(inverse, np.float64)
    theta = (np.asarray(positions, np.float64)[:, None] * attrs.get("scale", 1.0)) * inverse
    theta = np.concatenate([theta, theta], axis=-1).T[None, None]
    dtype = attrs.get("dtype", "fp16")
    return [cast(np.cos(theta), dtype), cast(np.sin(theta), dtype)]


def make_mask(session, args, attrs):
    """Query i (position offset + i) reads the cache columns before the offset and the real new rows up to i:
    `readonly_io` keys are [T cache columns ; S new rows]. With a `window` W the cache columns are kv_window's,
    positions offset − W …, and query i also reads no position W or more before its own. One query over a cache that
    holds its own position too (`state_blend`) reads the T columns up to the offset, or kv_window's that end there."""
    offset, t, s = _int(args[0]), attrs["capacity"], attrs["chunk"]
    length = _int(args[1]) if len(args) > 1 else s
    i = np.arange(s)[None]
    if not _mask_known(attrs):
        raise BundleError(f"the prototype runtime builds readonly_io masks, not {attrs['pattern']} for {s} rows")
    if attrs["pattern"] == "state_blend":
        j = np.arange(t)[:, None]
        keep = j <= offset if attrs.get("window") is None else j >= t - 1 - offset
        return [cast(np.where(keep, 0.0, MASKED)[None, :, None, :], attrs.get("dtype", "fp16"))]
    j = np.arange(t + s)[:, None]
    keep = np.where(j < t, j < offset, (j - t <= i) & (j - t < length))
    if attrs.get("window") is not None:
        keep = np.where(j < t, j >= t - offset, keep) & (j > i)
    return [cast(np.where(keep, 0.0, MASKED)[None, :, None, :], attrs.get("dtype", "fp16"))]


def _mask_known(attrs):
    """Whether the runtime builds the mask: over a cache and the call's new rows, or one row's over a written cache."""
    return attrs.get("pattern") == "readonly_io" or attrs.get("pattern") == "state_blend" and attrs.get("chunk") == 1


def kv_window(session, args, attrs):
    """The cache columns of positions offset − W … offset − 1, for `window` W, or with the pattern `state_blend` of
    offset − W + 1 … offset; zeros before position 0. Of several caches, one's channels after another's."""
    *caches, offset = args
    w, end = attrs["window"], _int(offset) + (attrs.get("pattern") == "state_blend")
    out, at = np.zeros((1, sum(c.shape[1] for c in caches), 1, w), caches[0].dtype), 0
    for cache in caches:
        rows = cache[..., max(0, end - w):end]
        out[:, at:at + cache.shape[1], :, w - rows.shape[3]:] = rows
        at += cache.shape[1]
    return [out]


def row_mask(session, args, attrs):
    """1 for a chunk's real rows (below the length), 0 for its padding: (1, 1, 1, S)."""
    keep = np.arange(attrs["chunk"]) < _int(args[0])
    return [cast(keep.reshape(1, 1, 1, -1), attrs.get("dtype", "fp16"))]


def conv_select(session, args, attrs):
    """The one-hot (1, 1, K − 1 + S, taps) that picks the next conv window from [old window ; chunk rows], the taps
    rows ending at the real length."""
    w, s = attrs["window"], attrs["chunk"]
    taps = attrs.get("taps", w)
    end = min(max(_int(args[0]), 0), s)
    rows = end + w - taps + np.arange(taps)
    out = np.zeros((w + s, taps), np.float32)
    out[rows[rows >= 0], np.arange(taps)[rows >= 0]] = 1
    return [cast(out[None, None], attrs.get("dtype", "fp16"))]


def kv_store(session, args, attrs):
    """The `readonly_io` write of new columns (1, C, 1, S) into the cache (1, C, 1, T) from the offset, skipping
    padded columns past the length; in place, as the cache is the session's. Into `caches` caches, each one's
    channels of the columns after another's."""
    count = attrs.get("caches", 1)
    caches, new, offset = args[:count], np.asarray(args[count]), _int(args[count + 1])
    n, at = _int(args[count + 2]) if len(args) > count + 2 else new.shape[3], 0
    if offset + n > caches[0].shape[3]:
        raise BundleError(f"the KV cache holds {caches[0].shape[3]} positions; writing {n} at {offset} overflows it")
    for cache in caches:
        cache[..., offset:offset + n] = new[:, at:at + cache.shape[1], :, :n]
        at += cache.shape[1]
    return list(caches)


def logits_merge(session, args, attrs):
    """Shards' logits (1, V_j, 1, S) to (S, V) in float32."""
    return [cast(np.concatenate([np.asarray(a)[0, :, 0, :].T for a in args], axis=-1), attrs.get("dtype", "fp32"))]


class ClusterTable(EmbeddingTable):
    """The table a clustered head scores tokens by, and the token ids of its clusters, one's after another's."""

    def __init__(self, directory):
        super().__init__(directory)
        (name,) = json.loads((pathlib.Path(directory) / "embedding.json").read_text())["beside"]
        self.ordering = self.tensors[name]


def cluster_sample(session, args, attrs, table):
    """The most likely next token (1,) among those of the `top` clusters of the highest scores: the one whose row of
    the table has the highest product with the row given."""
    clusters, row = (np.asarray(a, np.float32).reshape(-1) for a in args)
    held = session.runtime.tables[table]
    best = np.argsort(-clusters, kind="stable")[:attrs["top"]]
    tokens = held.ordering.reshape(attrs["clusters"], -1)[best].reshape(-1)
    return [np.asarray(tokens[np.argmax(held.rows(tokens) @ row)], np.int32).reshape(1)]


def sample(session, args, attrs):
    """The next token of each row of logits (S, V): the session's sampler (greedy by default)."""
    return [session.sampler(np.asarray(args[0], np.float32))]


HOST = {"host.embedding_lookup": embedding_lookup, "host.rope_tables": rope_tables, "host.make_mask": make_mask,
        "host.kv_window": kv_window, "host.row_mask": row_mask, "host.conv_select": conv_select,
        "host.kv_store": kv_store, "host.logits_merge": logits_merge, "host.sample": sample,
        "host.cluster_sample": cluster_sample}


def greedy(logits):
    return np.argmax(logits, axis=-1).astype(np.int32)


def sampler(temperature=1.0, top_p=1.0, top_k=0, seed=0):
    """A random sampler: the logits over `temperature`, the `top_k` most likely (0: all), then the smallest set whose
    probability reaches `top_p`."""
    rng = np.random.default_rng(seed)

    def draw(logits):
        out = []
        for row in np.atleast_2d(logits).astype(np.float64):
            order = np.argsort(-row)[:top_k or None]
            p = np.exp((row[order] - row[order[0]]) / max(temperature, 1e-6))
            p /= p.sum()
            keep = np.searchsorted(np.cumsum(p), top_p) + 1
            p = p[:keep] / p[:keep].sum()
            out.append(order[rng.choice(len(p), p=p)])
        return np.asarray(out, np.int32)
    return draw


class Runtime:
    """A bundle's component for Core ML on `units` ("cpu_and_ne" or "cpu_only"): each function loads when first
    called, and `hold` releases what a step program does not call."""

    def __init__(self, path, units="cpu_and_ne", component="text"):
        self.bundle = Bundle(path)
        self.component = self.bundle.component(component)
        if self.component.get("kind") == "encoder":
            raise BundleError(f"component {component} of {path} is an encoder, which has no sessions (a picture's: "
                              "soliton_runtime.pictures)")
        if problems := unsupported(self.component):
            raise BundleError(f"the prototype runtime cannot run {path}: {'; '.join(problems)}")
        self.functions = {f"{pathlib.PurePosixPath(f['package']).stem}.{f['name']}": f
                          for f in self.component["functions"]}
        self.units, self.models, self.sessions = UNITS[units], {}, weakref.WeakSet()
        pipeline = next(p for p in self.bundle.manifest["pipelines"] if component in p["components"])
        self.table = EmbeddingTable(self.bundle.inside(pipeline["host"]["embedding"],
                                                       f"pipeline {pipeline.get('name')}"))
        clustered = {s["table"] for steps in self.component["step_programs"].values() for s in steps
                     if s["op"] == "host.cluster_sample"}
        self.tables = {t: self.table if t == pipeline["host"]["embedding"] else
                       (ClusterTable if t in clustered else EmbeddingTable)(self.bundle.inside(t, "a lookup"))
                       for t in tables(self.component)}

    def model(self, key):
        """The function `package.name`, loaded from the package's compiled form beside it."""
        if key not in self.models:
            f = self.functions[key]
            package = pathlib.PurePosixPath(f["package"])
            compiled = self.bundle.inside((package.parent / "compiled" / f"{package.stem}.mlmodelc").as_posix(),
                                          f"function {key}")
            self.models[key] = ct.models.CompiledMLModel(str(compiled), self.units, function_name=f["name"])
        return self.models[key]

    def hold(self, keys):
        """Release every loaded function but `keys`, giving back the memory its weights wired; each session first
        reads out the states in the MLStates the released functions made."""
        released = {k for k in self.models if k not in keys}
        if released:
            for session in list(self.sessions):
                session.read_out(released)
            for key in released:                    # freed here unless a caller still holds the model
                del self.models[key]


DECAYS = ("plain", "two_part")   # decays the device does alone: two_part's halves are ordinary states (ADR-052)


def unsupported(component):
    """What a component asks that the prototype runtime does not do, though the bundle reader accepts it."""
    out = set()
    for s in component["states"]:
        if s["kind"] == "kv" and s.get("pattern") != "readonly_io":
            out.add(f"KV pattern {s.get('pattern')}")
        if s["kind"] == "recurrent" and s.get("decay") not in DECAYS:
            out.add(f"{s.get('decay')} decay")
    borrowed = {f"{n}[{layer}]" for s in component["states"] if s.get("owner") for n in s["names"] for layer in
                s["layers"]}
    for steps in component["step_programs"].values():
        for step in steps:
            op, attrs = step["op"], step.get("attrs", {})
            if _footprint(step)[1] & borrowed:
                out.add("steps that write another component's states")
            if op == "predict":
                if step.get("repeat", 1) != 1:
                    out.add("predict steps with repeat")
                continue
            if op not in HOST:
                out.add(f"host op {op}")
            if any(isinstance(step.get(k), dict) for k in ("in", "out")):
                out.add("named host-step bindings")
            if op == "host.kv_store" and step.get("pattern") != "readonly_io" or \
                    op == "host.make_mask" and not _mask_known(attrs):
                out.add(f"{op} pattern {step.get('pattern', attrs.get('pattern'))}")
            if op == "host.kv_store" and not isinstance(step.get("out"), dict) and \
                    _bindings(step.get("out")) not in ([], _stored(step)):
                out.add("host.kv_store results bound to another name than their cache")   # an alias of it per chunk
    return sorted(out)


def _bindings(value):
    return [] if value is None else [value] if isinstance(value, str) else list(value)


SAMPLER = "<sampler>"                           # the session's sampler, whose state each `host.sample` draw changes
GIVEN = "<given rows>"                          # the rows a caller gives for a chunk's placeholder tokens


def placeholders(step):
    """The tokens whose rows a step takes from the caller."""
    if step["op"] != "host.embedding_lookup":
        return set()
    return {p["token"] for p in step.get("attrs", {}).get("placeholders", []) if p.get("reads") is None}


def _stored(step):
    """The KV caches a `host.kv_store` step writes: its first input, or as many as its `caches`."""
    return _bindings(step.get("in"))[:step.get("attrs", {}).get("caches", 1)]


def _footprint(step):
    """The bindings a step reads and those it writes. A `predict` step's states are both, as are a KV store's caches,
    which it writes in place whether it names them as its outputs or not, and the sampler of a `host.sample` step."""
    if step["op"] == "predict":
        states = set(step.get("states") or ())
        return set(step["in"].values()) | states, set(step["out"].values()) | states
    reads, writes = set(_bindings(step.get("in"))), set(_bindings(step.get("out")))
    if step["op"] == "host.kv_store":
        writes.update(_stored(step))
    if step["op"] == "host.sample":
        reads.add(SAMPLER)
        writes.add(SAMPLER)
    if placeholders(step):
        reads.add(GIVEN)
    return reads, writes


def stages(steps, persistent):
    """A step program's steps in stages, each of which can run over all of a prompt's chunks before the next stage
    runs: first the host steps that need no call, then each `predict` step with the later host steps that depend on it
    but on no later call.
    - A step depends on an earlier one that writes a binding it reads or writes, or reads one it writes. Each step goes
      in the earliest stage after every step it depends on, and a stage keeps the program's order, so each chunk's
      steps see the bindings they would see in order.
    - A binding in `persistent` (a KV cache or a state) carries from chunk to chunk, as does the sampler. If the
      program writes one that steps in two stages touch, a chunk's later stage would run after the next chunk's
      earlier one; the program is then a single stage, run chunk by chunk.
    - A KV cache that only KV stores write is the exception, as a call reads its columns before the chunk's position
      alone (its mask hides the rest), which neither the chunk's own store nor a later chunk's writes. Its store goes
      with the call that makes its columns, or the first that reads the cache, and a stage after that may read it too,
      by when every chunk's columns are there; one before may not. A window of it (`host.kv_window`) is read with the
      first call that takes it, not ahead of every call."""
    footprints = [_footprint(s) for s in steps]
    writers = {b: {s["op"] for s, (_, w) in zip(steps, footprints, strict=True) if b in w} for b in persistent}
    caches = {b for b, ops in writers.items() if ops == {"host.kv_store"}}
    stage, calls = [], 0
    for j, (reads, writes) in enumerate(footprints):
        if steps[j]["op"] == "predict":
            calls += 1                              # after every earlier stage
            stage.append(calls)
            continue
        earlier = list(zip(stage, footprints[:j], strict=True))
        after = [n for n, (r, w) in earlier if w & (reads | writes) or r & (writes - caches)]
        first = [n for n, (r, _) in earlier if r & writes & caches]
        stage.append(max([*after, *([min(first)] if first else [])], default=0))
    for j, (reads, made) in enumerate(footprints):
        if steps[j]["op"] == "host.kv_window":      # as late as the later steps it must run before allow
            stage[j] = min((n for n, (r, w) in zip(stage[j + 1:], footprints[j + 1:], strict=True)
                            if made & (r | w) or w & (reads - caches)), default=stage[j])
    for b in {*persistent, SAMPLER}:
        touched = {n for n, (r, w) in zip(stage, footprints, strict=True) if b in r | w}
        stored = {n for n, (_, w) in zip(stage, footprints, strict=True) if b in w}
        if len(touched) > 1 and stored and not (b in caches and stored == {min(touched)}):
            return [list(steps)]
    return [group for n in range(calls + 1) if (group := [s for s, m in zip(steps, stage, strict=True) if m == n])]


def needed(steps, kept):
    """The steps of a program that a run must make when only the bindings in `kept` outlive it: those that write one,
    or draw from the sampler, and those that write what such a step reads. A prefill keeps the persistent bindings
    alone, so a call that only makes hidden rows for calls like it (the blocks after a stack's last KV cache of its
    own, which read earlier blocks' caches) is not made, nor its function loaded."""
    live, made = {*kept, SAMPLER}, []
    for step in reversed(steps):
        reads, writes = _footprint(step)
        if writes & live:
            live |= reads
            made.append(step)
    return made[::-1]


class Session:
    """One conversation's state on a runtime, at KV capacity `capacity` (the largest bucket by default). A component
    that reads another one's KV caches (a drafter) has them from `lender`, a session of that component at the same
    capacity: the same buffers, which the lender's own steps write."""

    def __init__(self, runtime, capacity=None, sampler=greedy, lender=None):
        self.runtime, self.sampler, self.position = runtime, sampler, 0
        kv = next((s for s in runtime.component["states"] if s["kind"] == "kv"), None)
        self.capacity = capacity or (max(kv["buckets"]) if kv else None)
        self.programs = runtime.component["step_programs"]
        self.persistent, self.mlstates, self.staged = {}, {}, {}
        runtime.sessions.add(self)
        for s in runtime.component["states"]:
            shape = [self.capacity if d == "T" else d for d in s["shape_per_layer"]]
            for name in s["names"]:
                for layer in s["layers"]:
                    self.persistent[f"{name}[{layer}]"] = np.zeros(shape, np.float16) if s.get("owner") is None else \
                        self._lent(lender, s["owner"], f"{name}[{layer}]", shape)

    @staticmethod
    def _lent(lender, owner, binding, shape):
        """The buffer of a state that component `owner` holds, in `lender`."""
        if lender is None or lender.runtime.component["name"] != owner:
            raise BundleError(f"{binding} is a state of component {owner}: give the session one of {owner} as lender")
        buffer = lender.persistent.get(binding)
        found = None if buffer is None else list(buffer.shape)
        if found != shape:
            raise BundleError(f"the lender's {binding} is {found}, not {shape}")
        return buffer

    def state(self, key, bindings):
        """The MLState of the states `bindings` in the function's package, made by the first function to use them:
        zero, or the values read out, by binding, when the function that made the previous one was released."""
        ident = (key.split(".", 1)[0], tuple(bindings))
        maker, held = self.mlstates.get(ident, (None, {}))
        if isinstance(held, dict):
            if not held and (taken := set(bindings) & {b for other in self.mlstates for b in other[1]}):
                raise BundleError(f"{key} binds states {sorted(taken)} that the session holds in another group: they "
                                  "would start from zero")
            ports = self.runtime.functions[key].get("states", [])
            if len(ports) != len(bindings):
                raise BundleError(f"{key} has {len(ports)} states; its step binds {len(bindings)}")
            state = self.runtime.model(key).make_state()
            for port, b in zip(ports, bindings, strict=True):
                state.write_state(port["name"], held[b] if held else np.zeros(port["shape"], np.float32))
            self.mlstates[ident] = key, state
            return state
        return held

    def read_out(self, keys):
        """Hold as host arrays, by binding, the states in the MLStates the functions `keys` made, before their
        release."""
        for ident, (maker, held) in list(self.mlstates.items()):
            if maker in keys and not isinstance(held, dict):
                ports = self.runtime.functions[maker].get("states", [])
                self.mlstates[ident] = maker, {b: held.read_state(port["name"])
                                               for port, b in zip(ports, ident[1], strict=True)}

    def _eager(self, name):
        """The eager functions that step program `name` calls."""
        return {s["function"] for s in self.programs[name] if s["op"] == "predict"
                and self.runtime.functions[s["function"]]["load"] == "eager"}

    def prepare(self, name):
        """Ready step program `name`: every other function released and its eager ones loaded (a run loads the rest
        as it calls them), so that its first run is timed like the rest."""
        keys = self._eager(name)
        self.runtime.hold(keys)
        for key in sorted(keys):
            self.runtime.model(key)

    def run(self, name, inputs):
        """One run of step program `name` on the session's inputs, the runtime holding only the functions it calls;
        returns its bindings."""
        return self._run(name, [inputs])[0]

    def _run(self, name, chunks, keep=True):
        """Step program `name` over `chunks` (each chunk's inputs), each of its stages over every chunk before the
        next, so that a function loads once for all of them; one that loads on demand is released when the run next
        calls another. Returns each chunk's bindings. Without `keep`, only the steps that the persistent bindings need
        run (`needed`), and a chunk's bindings that no later stage reads are dropped when it finishes a stage, as a
        long prompt's chunks would otherwise hold every segment's results.
        The run first releases every loaded function but the eager ones it calls, so an on-demand function that a
        failed run left loaded is not held beside the next."""
        program = self.programs[name]
        self.runtime.hold(self._eager(name))
        if (name, keep) not in self.staged:
            self.staged[name, keep] = stages(program if keep else needed(program, self.persistent), self.persistent)
        staged = self.staged[name, keep]
        order = [(n, c, s) for n, group in enumerate(staged) for c in range(len(chunks)) for s in group]
        last = {b: n for n, group in enumerate(staged) for s in group for b in _footprint(s)[0]}
        released, after = set(), None
        for i in reversed(range(len(order))):
            step = order[i][2]
            if step["op"] == "predict":
                if step["function"] != after and self.runtime.functions[step["function"]]["load"] == "on_demand":
                    released.add(i)
                after = step["function"]
        local = [{b: v for b, v in inputs.items() if keep or b in last} for inputs in chunks]
        for i, (n, c, step) in enumerate(order):
            bindings = collections.ChainMap(local[c], self.persistent)
            if step["op"] == "predict":
                results = self.predict(step, bindings).items()
                if i in released:
                    self.runtime.hold(set(self.runtime.models) - {step["function"]})
            else:
                named = {"table": step["table"]} if "table" in step else {}
                if GIVEN in local[c] and placeholders(step):
                    named["given"] = local[c][GIVEN]
                results = zip(_bindings(step.get("out")),                           # a KV store may name none
                              HOST[step["op"]](self, [bindings[b] for b in _bindings(step.get("in"))],
                                               step.get("attrs", {}), **named), strict="out" in step)
            for b, r in results:
                (self.persistent if b in self.persistent else local[c])[b] = r
            if not keep and (i + 1 == len(order) or order[i + 1][:2] != (n, c)):    # chunk c's stage n is done
                for b in [b for b in local[c] if last.get(b, -1) <= n]:
                    del local[c][b]
        return [{**self.persistent, **values} for values in local]

    def predict(self, step, bindings):
        """A `predict` step's outputs by binding: its function run by Core ML, on its package's MLState when it has
        Core ML states."""
        key = step["function"]
        feed = {n: np.asarray(bindings[b], np.float16) for n, b in step["in"].items()}
        model = self.runtime.model(key)
        out = model.predict(feed, state=self.state(key, step["states"])) if step.get("states") else \
            model.predict(feed)
        return {b: out[n] for n, b in step["out"].items()}

    def _given(self, name, ids, rows):
        """Which of `ids` take the caller's `rows` (n, D): one row for each placeholder token, in order."""
        tokens = set().union(*(placeholders(s) for s in self.programs.get(name, [])))
        if not tokens:
            raise BundleError(f"{name} takes no rows from the caller: the bundle has no such program, or none of its "
                              "lookups has a placeholder token")
        taken = np.isin(np.asarray(ids), sorted(tokens))
        width = next(s["attrs"]["shape"][1] for s in self.programs[name] if placeholders(s))
        if rows.ndim != 2 or rows.shape != (int(taken.sum()), width):
            raise BundleError(f"rows of shape {rows.shape} for {int(taken.sum())} placeholder tokens of width {width}")
        return taken

    def prefill(self, ids, rows=None):
        """Every token of `ids` into the states: the prefill program over the prompt's chunks, stage by stage (by
        decode steps without one). `rows` (n, D) are the rows of the prompt's placeholder tokens, in order, as the
        program takes them; a prompt with rows needs the prefill program. A call that fails leaves the states
        part-way through the prompt, and the session cannot go on."""
        self._room(len(ids))
        name = f"prefill_t{self.capacity}"
        if rows is not None:
            rows = np.asarray(rows, np.float32)
            before = np.concatenate([[0], np.cumsum(self._given(name, ids, rows))])
        if name not in self.programs:
            for token in ids:
                self.decode(token)
            return
        chunk, chunks = self.programs[name][0]["attrs"]["shape"][-1], []
        for start in range(0, len(ids), chunk):
            part = np.asarray(ids[start:start + chunk], np.int32)
            tokens = np.zeros(chunk, np.int32)
            tokens[:len(part)] = part
            chunks.append({"tokens": tokens, "position": np.array(self.position + start, np.int32),
                           "lengths": np.array([len(part)], np.int32)})
            if rows is not None:
                chunks[-1][GIVEN] = rows[before[start]:before[start + len(part)]]
        if chunks:
            self._run(name, chunks, keep=False)
        self.position += len(ids)

    def decode(self, token):
        """One decode step of `token` at the session's position: (logits (V,), the next token)."""
        self._room(1)
        out = self.run(f"decode_t{self.capacity}", {"tokens": np.array([token], np.int32),
                                                    "position": np.array(self.position, np.int32)})
        self.position += 1
        return np.asarray(out["logits"], np.float32).reshape(-1), _int(out["next_token"])

    def _room(self, n):
        if self.capacity is not None and self.position + n > self.capacity:
            raise BundleError(f"the KV cache holds {self.capacity} positions; {n} more at position {self.position} "
                              "would overflow it")

    def generate(self, prompt, max_tokens, stop=()):
        """The prompt prefilled but its last token, which decode takes and continues from: ([tokens], [logits])."""
        if not prompt:
            raise BundleError("an empty prompt")
        self.prefill(list(prompt[:-1]))
        token, tokens, logits = prompt[-1], [], []
        for _ in range(max_tokens):
            row, token = self.decode(token)
            tokens.append(token)
            logits.append(row)
            if token in stop:
                break
        return tokens, logits
