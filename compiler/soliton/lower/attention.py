"""P7 `lower_attention` with P8 `realize_state` for KV caches in the `readonly_io` pattern (05-ir-and-passes.md,
06-state.md, M0's graphs in EXP-0017). After P6, a full-attention block writes its new K and V into the cache at the
position (`soliton.kv_write`) and attends over the whole capacity with the traced mask; this pass makes the cache a
host-owned (1, kvh·hd, 1, T) input read in place, as the Neural Engine wants it:

- scores over [cache (T) ; new keys (S)], grouped by KV head as (1, kvh, keys, rep·S) so the cache needs no copy;
- the mask (1, T + S, 1, S) at −40000 built by `host.make_mask(offset[, length])`, softmax over the keys;
  (with one KV head and a prompt chunk of WIDE rows or more, over the cache and the new keys joined, which every query
  head reads as they are: (1, H, keys, S), faster there and slower for a few rows);
- the output regrouped into heads (1, H, hd, S) and, through the traced transpose and reshape, rows (1, H·hd, 1, S);
- the new K and V (1, kvh·hd, 1, S) written by `host.kv_store`, which skips padded columns, as the next cache.

A prefill block gains mlx-lm's `lengths` input, which the traced mask had encoded. The traced mask input goes.

A cache with a sliding window W (its StateDecl's `window`) shorter than the capacity is read through
`host.kv_window`: the W columns before the position, in place of all T. The mask over them has the window too, which
narrows with each later row of a chunk. The cache itself keeps every column, so a session can still go back to any
earlier position.

A block that attends over another block's cache takes that cache and the rows its owner adds in the same call
(`kv_k_new`, `kv_v_new`) as arguments. Those become the owner's columns, (1, kvh·hd, 1, S), and the block stores
nothing.

A component that reads the caches of another one (a drafter over the main model's) attends over the state arguments
themselves, one row a call: every row it reads was written before the call, its own position's too, so there are no new
keys to join, and nothing is stored. Its scores are over the cache alone, with the mask over the columns up to and
including the position, as after a write (`state_blend`), and a window ends at the position (`host.kv_window` with that
pattern).

Attention without a cache (an encoder's, over the rows of the call itself) becomes one `ne.attention` over (1, H, D, S)
heads, with the additive mask it was given: a back end has an operation of its own for it.

The pass computes what the traced graph does on every real row and every cache column the host keeps, for masks the
host builds from the position: padded rows' outputs and columns are not used (06-state.md)."""
from soliton import ir

from .rewrite import Graph, consistent, restated, stamp, substitute

PASS = "P7"
WIDE = 16                                            # the rows from which one KV head is broadcast over the queries
NEW_ROWS = frozenset({"kv_k_new", "kv_v_new"})       # the rows another block adds to the cache this one reads


class Attention:
    def __init__(self, f, windows):
        self.f, self.g, self.windows = f, Graph(f), windows
        self.values, self.ops, self.n = dict(self.g.values), [], 0
        self.ports, self.result_ports, self.dropped = {}, {}, set()
        self.roles = {p.value: p.role for p in f.args}

    def new(self, shape, dtype, layout, hint):
        self.n += 1
        v = ir.Value(f"{hint}.p7.{self.n}", tuple(shape), dtype, layout)
        self.values[v.id] = v
        return v.id

    def one(self, kind, operands, attrs, origin, layout="bc1s"):
        ((shape, dtype),) = ir.infer(kind, [self.values[o] for o in operands], attrs)
        out = self.new(shape, dtype, layout, origin.id)
        self.ops.append(stamp(ir.Op(f"{origin.id}.p7.{self.n}", kind, list(operands), [out], attrs,
                                    {"params": origin.provenance.get("params", []),
                                     "passes": list(origin.provenance.get("passes", []))}), PASS))
        return out

    def const(self, x, origin):
        """A scalar constant at full precision (weak in the ne rules)."""
        self.n += 1
        v = ir.Value(f"{origin.id}.p7c.{self.n}", (), "fp32", const={"inline": float(x)})
        self.values[v.id] = v
        return v.id

    def bc_of(self, std):
        """The (1, heads, hd, S) value P6 bridged a per-head standard value back from; or, for the rows another block
        adds to a cache, an argument of their (1, heads·hd, 1, S) columns in that shape; None otherwise."""
        op = self.g.producer.get(std)
        if self.roles.get(std) in NEW_ROWS:
            _, heads, s, hd = self.values[std].shape
            if std not in self.ports:
                self.ports[std] = self.new((1, heads * hd, 1, s), self.values[std].dtype, "bc1s", std)
            origin = ir.Op(f"{std}.in", "", [], [], {}, {"params": [], "passes": []})
            return self.one("ne.reshape", [self.ports[std]], {"shape": [1, heads, hd, s]}, origin, "bc1s_heads")
        if op is not None and op.kind == "ne.transpose" and list(op.attrs["perm"]) == [0, 1, 3, 2]:
            return op.operands[0]
        return None

    def is_state(self, vid):
        return any(p.value == vid and p.state is not None for p in self.f.args)

    def only_read_here(self, write, att):
        """Whether the written cache is read by this attention and by its own state's result, and nothing else: the
        pass drops the write and hands that result the host's stored buffer. A block that writes the rows another
        block adds has no such result: that block's state is not its own to write."""
        state = next(p.state for p in self.f.args if p.value == write.operands[0])
        ports = [p.state for p in self.f.results if p.value == write.results[0]]
        return self.g.readers.get(write.results[0], []) == [att] and \
            ports == ([] if self.roles.get(write.operands[1]) in NEW_ROWS else [state])

    def cache(self, arg):
        """The C1T cache argument replacing the standard cache argument `arg`; returns (c1t, kvh, hd, T)."""
        if arg not in self.ports:
            _, kvh, t, hd = self.values[arg].shape
            c1t = self.new((1, kvh * hd, 1, t), self.values[arg].dtype, "bc1s", arg)
            self.ports[arg] = c1t
        _, kvh, t, hd = self.values[arg].shape
        return self.ports[arg], kvh, hd, t

    def window(self, arg):
        """The sliding window of the standard cache argument `arg`, when it is shorter than the capacity; else None."""
        w = self.windows.get(next(p.state for p in self.f.args if p.value == arg))
        return w if w is not None and w < self.values[arg].shape[2] else None

    def written(self, att, position):
        """Attention of one row over caches that another component's programs wrote, their arguments its keys and
        values as they are; False when it is not of that kind."""
        q_std, k_std, v_std, *mask = att.operands
        if not mask or att.attrs.get("mask") != "array" or self.values[mask[0]].shape[:3] != (1, 1, 1) or \
                not self.is_state(k_std) or not self.is_state(v_std) or \
                self.values[k_std].shape != self.values[v_std].shape:
            return False
        window, q = self.window(k_std), self.bc_of(q_std)
        if q is None or window != self.window(v_std):
            return False
        (kc, _, _, t), (vc, *_) = self.cache(k_std), self.cache(v_std)
        if window is not None:
            kc, vc, t = *(self.one("host.kv_window", [c, position], {"window": window, "pattern": "state_blend"}, att)
                          for c in (kc, vc)), window
        attrs = {"capacity": t, "chunk": 1, "pattern": "state_blend", "dtype": self.values[q].dtype,
                 **({} if window is None else {"window": window})}
        built = self.one("ne.reshape", [self.one("host.make_mask", [position], attrs, att)], {"shape": [1, 1, t, 1]},
                         att)
        out = self.grouped(att, q, (kc, vc), None, built)
        self.ops.append(stamp(ir.Op(f"{att.id}.std", "ne.transpose", [out], att.results, {"perm": [0, 1, 3, 2]},
                                    {"params": [], "passes": []}), PASS))
        self.dropped.add(mask[0])
        return True

    def lower(self, att, position, lengths):
        g, origin = self.g, att
        q_std, k_cache_std, v_cache_std, mask = att.operands
        writes = [g.producer.get(k_cache_std), g.producer.get(v_cache_std)]
        if att.attrs.get("mask") != "array" or g.values[mask].shape[:2] != (1, 1) or any(
                w is None or w.kind != "soliton.kv_write" or w.operands[2] != position or w.attrs.get("axis", 2) != 2
                or not self.is_state(w.operands[0]) or not self.only_read_here(w, att) for w in writes):
            return False
        if self.values[k_cache_std].shape != self.values[v_cache_std].shape:
            return False                          # the regrouping reads V with K's head dimension
        window = self.window(writes[0].operands[0])
        if window != self.window(writes[1].operands[0]):
            return False
        q, k_new, v_new = self.bc_of(q_std), self.bc_of(writes[0].operands[1]), self.bc_of(writes[1].operands[1])
        if None in (q, k_new, v_new):
            return False
        (kc, kvh, hd, t), (vc, *_) = (self.cache(w.operands[0]) for w in writes)
        stores = [(w, c, new) for w, c, new in ((writes[0], kc, k_new), (writes[1], vc, v_new))
                  if self.roles.get(w.operands[1]) not in NEW_ROWS]
        self.dropped.update(w.id for w in writes)
        if window is not None:
            kc, vc = (self.one("host.kv_window", [c, position], {"window": window}, w)
                      for w, c in zip(writes, (kc, vc), strict=True))
            t = window
        _, heads, _, s = self.values[q].shape
        rep, dtype = heads // kvh, self.values[q].dtype
        attend = self.broadcast if kvh == 1 and rep > 1 and s >= WIDE else self.grouped
        built = self.mask_of(position, lengths, t, s, dtype, origin, window)
        heads_out = attend(att, q, (kc, vc), (k_new, v_new), built)
        self.ops.append(stamp(ir.Op(f"{att.id}.std", "ne.transpose", [heads_out], att.results, {"perm": [0, 1, 3, 2]},
                                    {"params": [], "passes": []}), PASS))
        for write, cache, new_rows in stores:
            columns = self.one("ne.reshape", [new_rows], {"shape": [1, kvh * hd, 1, s]}, write)
            stored = self.one("host.kv_store", [cache, columns, position, *([lengths] if lengths else [])], {}, write)
            self.result_ports[write.results[0]] = stored
        self.dropped.add(mask)
        return True

    def stateless(self, att):
        """Attention whose keys and values are the call's own, a head of them for each of the queries', as one op; False
        when it is not of that kind."""
        q_std, k_std, v_std, *mask = att.operands
        kinds = {getattr(self.g.producer.get(v), "kind", None) for v in (k_std, v_std)}
        if "soliton.kv_write" in kinds or any(self.is_state(v) or self.roles.get(v) in NEW_ROWS for v in att.operands) \
                or att.attrs.get("mask", "none") not in ("none", "array") or att.attrs.get("output_gate") or \
                any(self.values[m].dtype == "bool" for m in mask):
            return False
        heads = [self.bc_of(v) for v in (q_std, k_std, v_std)]
        if None in heads or self.values[heads[0]].shape[1] != self.values[heads[1]].shape[1]:
            return False
        out = self.one("ne.attention", [*heads, *mask], {"scale": att.attrs["scale"]}, att, "bc1s_heads")
        self.ops.append(stamp(ir.Op(f"{att.id}.std", "ne.transpose", [out], att.results, {"perm": [0, 1, 3, 2]},
                                    {"params": [], "passes": []}), PASS))
        return True

    def grouped(self, origin, q, caches, new, mask):
        """The heads' outputs (1, H, hd, S) with the queries of each KV head's heads side by side: (1, kvh, hd,
        rep·S), whose scores over the cache and over the new keys are made apart, so the cache needs no copy; without
        new keys (`new` None), over the cache alone."""
        (_, heads, hd, s), (_, columns, _, t) = self.values[q].shape, self.values[caches[0]].shape
        kvh = columns // hd
        rep = heads // kvh
        grouped = self.one("ne.reshape", [q], {"shape": [kvh, rep, hd, s]}, origin, "bc1s_heads")
        grouped = self.one("ne.transpose", [grouped], {"perm": [0, 2, 1, 3]}, origin, "bc1s_heads")
        grouped = self.one("ne.reshape", [grouped], {"shape": [1, kvh, hd, rep * s]}, origin, "bc1s_heads")
        grouped = self.one("ne.mul", [grouped, self.const(origin.attrs["scale"], origin)], {}, origin,
                           "bc1s_heads")
        k_cache, v_cache = (self.one("ne.reshape", [c], {"shape": [1, kvh, hd, t]}, origin, "bc1s_heads")
                            for c in caches)
        scores = self.one("ne.matmul", [k_cache, grouped], {"transpose_x": True}, origin)
        if new is not None:
            scores = self.one("ne.concat", [scores, self.one("ne.matmul", [new[0], grouped], {"transpose_x": True},
                                                             origin)], {"axis": 2}, origin)
        if rep > 1:
            mask = self.one("ne.concat", [mask] * rep, {"axis": 3}, origin)
        p = self.one("ne.softmax", [self.one("ne.add", [scores, mask], {}, origin)], {"axis": 2}, origin)
        width = rep * s
        if new is None:
            out = self.one("ne.matmul", [v_cache, p], {}, origin)
        else:
            old = self.one("ne.slice", [p], {"begin": [0, 0, 0, 0], "end": [1, kvh, t, width]}, origin)
            rest = self.one("ne.slice", [p], {"begin": [0, 0, t, 0], "end": [1, kvh, t + s, width]}, origin)
            out = self.one("ne.add", [self.one("ne.matmul", [v_cache, old], {}, origin),
                                      self.one("ne.matmul", [new[1], rest], {}, origin)], {}, origin)
        out = self.one("ne.reshape", [out], {"shape": [kvh, hd, rep, s]}, origin, "bc1s_heads")
        out = self.one("ne.transpose", [out], {"perm": [0, 2, 1, 3]}, origin, "bc1s_heads")
        return self.one("ne.reshape", [out], {"shape": [1, heads, hd, s]}, origin, "bc1s_heads")

    def broadcast(self, origin, q, caches, new, mask):
        """The heads' outputs (1, H, hd, S) with one KV head, whose keys and values, the new ones after the cache's,
        every query head reads by broadcasting: (1, 1, hd, T + S). They are joined as (1, hd, 1, ·) columns: the
        Neural Engine's compiler refuses the graph that joins them as heads."""
        (_, _, hd, s), (_, _, _, t) = self.values[q].shape, self.values[caches[0]].shape
        joined = [self.one("ne.concat", [c, self.one("ne.reshape", [n], {"shape": [1, hd, 1, s]}, origin)],
                           {"axis": 3}, origin) for c, n in zip(caches, new, strict=True)]
        keys, held = (self.one("ne.reshape", [c], {"shape": [1, 1, hd, t + s]}, origin, "bc1s_heads") for c in joined)
        scaled = self.one("ne.mul", [q, self.const(origin.attrs["scale"], origin)], {}, origin, "bc1s_heads")
        scores = self.one("ne.matmul", [keys, scaled], {"transpose_x": True}, origin)
        p = self.one("ne.softmax", [self.one("ne.add", [scores, mask], {}, origin)], {"axis": 2}, origin)
        return self.one("ne.matmul", [held, p], {}, origin, "bc1s_heads")

    def mask_of(self, position, lengths, t, s, dtype, origin, window):
        """The mask the host makes, over the cache's columns and the new ones: (1, 1, T + S, S)."""
        attrs = {"capacity": t, "chunk": s, "pattern": "readonly_io", "dtype": dtype,
                 **({} if window is None else {"window": window})}
        built = self.one("host.make_mask", [position, *([lengths] if lengths else [])], attrs, origin)
        return self.one("ne.reshape", [built], {"shape": [1, 1, t + s, s]}, origin)

    def run(self):
        f = self.f
        position = next((p.value for p in f.args if p.role == "position"), None)
        attentions = [op for op in f.ops if op.kind == "soliton.attention"]
        if not attentions:
            return f, None
        if position is None:
            for op in f.ops:
                if op.kind != "soliton.attention" or not self.stateless(op):
                    self.ops.append(op)
            return substitute(ir.Function(f.name, f.entry, f.args, f.results, f.states, list(self.values.values()),
                                          self.ops, f.regions), self.ops, {}), None
        S = self.values[attentions[0].operands[0]].shape[2]
        lengths = next((p.value for p in f.args if p.role == "lengths"), None)
        added = None
        if S > 1 and lengths is None:
            lengths = added = self.new((1,), "int32", "std", "lengths")
        lowered = {}
        for op in f.ops:
            if op.kind == "soliton.attention" and (self.lower(op, position, lengths) or self.written(op, position)):
                lowered[op.id] = True
                continue
            if op.id in self.dropped:
                continue
            self.ops.append(op)
        if not lowered:
            return f, None
        self.ops = [op for op in self.ops if op.id not in self.dropped]
        args = []
        for p in f.args:
            if p.value in self.dropped:
                continue
            args.append(ir.Port(self.ports.get(p.value, p.value), p.role, p.state))
            if p.role == "position" and added:
                args.append(ir.Port(added, "lengths"))
        results = [ir.Port(self.result_ports.get(p.value, p.value), p.role, p.state) for p in f.results]
        out = ir.Function(f.name, f.entry, args, results, f.states, list(self.values.values()), self.ops, f.regions)
        decls = {p.state: tuple(self.values[p.value].shape) for p in args
                 if p.state is not None and p.value in self.ports.values()}
        return substitute(out, out.ops, {}), decls


def run(module):
    """P7 and the KV part of P8 over every function of the module; every block's KV states become C1T host buffers,
    the shape its template's function now declares."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    functions, changed, windows = [], {}, {s.name: s.window for s in module.states}
    for f in module.functions:
        if f.name in references:
            functions.append(f)
            continue
        g, states = Attention(f, windows).run()
        functions.append(g)
        if states:
            changed[f.name] = states
    out = ir.Module(module.stage, module.metadata, module.functions, module.weights, restated(module, changed),
                    module.templates)
    return consistent(out, functions)
