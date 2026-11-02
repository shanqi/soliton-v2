"""P8b `lower_linear_attention` with P8's DeltaNet states (05-ir-and-passes.md, 06-state.md, 07-linear-attention.md):
the decode formulation of M0's graphs (EXP-0012, EXP-0017 `gdn_decode`). A decode step (S = 1) of a Gated DeltaNet
block holds two states, each realized for the Neural Engine and overwritten whole:

- the conv window as the 4-tap state (1, K, 1, C): the step appends its row to the last K − 1, reduces the window
  against the depthwise kernel, and the window is the next state (a (1, C, 1, K − 1) window failed, EXP-0012);
- the recurrent state grouped as (1, hk, dk, r·dv), `mmGy`, S'[j, d, r'·dv + v] = S[j·r + r', v, d]: query and key
  head j serves its r value heads, so the decay, the delta rule and the readout are two rank-4 matmuls and a
  reduction: Sg = S'·g, δ = (v − k·Sg)·β, S'' = Sg + kᵀ·δ, y = Σ_d S''·q.

The gates β = sigmoid(b) and g = exp(−exp(A_log)·softplus(a + dt_bias)) are computed per value head and expanded to
(1, hk, 1, r·dv). Their fp16-accurate composed forms are P4's (EXP-0012). Prefill's chunked form is to come; prefill
functions are left as they are. The check is fp32 tolerance, the states compared through their realizations."""
from soliton import ir

from .rewrite import Graph, consistent, stamp, substitute

PASS = "P8b"
TAPS, MMGY = "taps", "mmgy"


class Decode:
    def __init__(self, f):
        self.f, self.g = f, Graph(f)
        self.values, self.ops, self.n = dict(self.g.values), [], 0
        self.args, self.results, self.dropped = {}, {}, set()

    def new(self, shape, dtype, layout, hint):
        self.n += 1
        v = ir.Value(f"{hint}.p8b.{self.n}", tuple(shape), dtype, layout)
        self.values[v.id] = v
        return v.id

    def one(self, kind, operands, attrs, origin, layout="std", into=None):
        """One op; its result is `into` (an existing value it now defines) or a new value."""
        ((shape, dtype),) = ir.infer(kind, [self.values[o] for o in operands], attrs)
        if into is not None and self.values[into].dtype != dtype:            # the declared dtype stands (P4 sets it)
            computed = self.one(kind, operands, attrs, origin, layout)
            return self.one("soliton.cast", [computed], {"dtype": self.values[into].dtype}, origin, layout, into)
        out = into if into is not None else self.new(shape, dtype, layout, origin.id)
        self.ops.append(stamp(ir.Op(f"{origin.id}.p8b.{self.n}.{len(self.ops)}", kind, list(operands), [out], attrs,
                                    {"params": origin.provenance.get("params", []),
                                     "passes": list(origin.provenance.get("passes", []))}), PASS))
        return out

    def const(self, x, dtype, origin, shape=()):
        self.n += 1
        v = ir.Value(f"{origin.id}.p8bc.{self.n}", tuple(shape), dtype, const={"inline": x})
        self.values[v.id] = v
        return v.id

    def state_arg(self, std, shape, dtype, layout):
        """The realized argument standing for the standard state argument `std`."""
        if std not in self.args:
            self.args[std] = self.new(shape, dtype, layout, std)
        return self.args[std]

    def conv(self, op):
        """causal_conv1d at S = 1 over the 4-tap window state."""
        x, window, w = op.operands
        _, s, c = self.values[x].shape
        _, k_minus, _ = self.values[window].shape
        taps = k_minus + 1
        if s != 1 or not self.is_state(window):
            return False
        state = self.state_arg(window, (1, taps, 1, c), self.values[window].dtype, TAPS)
        row = self.one("ne.reshape", [x], {"shape": [1, 1, 1, c]}, op)
        kept = self.one("ne.slice", [state], {"begin": [0, 1, 0, 0], "end": [1, taps, 1, c]}, op, TAPS)
        win = self.one("ne.concat", [kept, row], {"axis": 1}, op, TAPS)
        kernel = self.weight_as(w, (1, c, taps, 1))
        kernel = self.one("ne.transpose", [kernel], {"perm": [0, 2, 3, 1]}, op, TAPS)   # folded at emission
        total = self.one("ne.reduce_sum", [self.one("ne.mul", [win, kernel], {}, op, TAPS)],
                         {"axes": [1], "keep_dims": True}, op)
        act = self.one("ne.silu", [total], {}, op) if op.attrs.get("activation") == "silu" else total
        self.one("ne.reshape", [act], {"shape": [1, 1, c]}, op, into=op.results[0])
        self.results[op.results[1]] = win
        return True

    def recurrence(self, op):
        """gated_delta at S = 1 over the mmGy state."""
        q, k, v, a, b, a_log, dt_bias, state, *mask = op.operands
        _, s, hk, dk = self.values[q].shape
        hv, dv = self.values[v].shape[2:]
        if s != 1 or mask or not self.is_state(state):
            return False
        r = hv // hk
        dtype = self.values[state].dtype
        st = self.state_arg(state, (1, hk, dk, r * dv), dtype, MMGY)
        q4 = self.one("ne.reshape", [q], {"shape": [1, hk, dk, 1]}, op, MMGY)
        k_row = self.one("ne.reshape", [k], {"shape": [1, hk, 1, dk]}, op, MMGY)
        v_row = self.one("ne.reshape", [v], {"shape": [1, hk, 1, r * dv]}, op, MMGY)
        ones = self.const([[[[1.0] * dv]]], dtype, op, (1, 1, 1, dv))

        def expanded(gate):                                    # (1, 1, hv) per value head -> (1, hk, 1, r·dv)
            heads = self.one("ne.reshape", [gate], {"shape": [1, hk, r, 1]}, op, MMGY)
            wide = self.one("ne.mul", [heads, ones], {}, op, MMGY)
            return self.one("ne.reshape", [wide], {"shape": [1, hk, 1, r * dv]}, op, MMGY)
        beta = expanded(self.one("ne.sigmoid", [b], {}, op))
        shifted = self.one("ne.add", [a, dt_bias], {}, op)
        softplus = self.one("ne.log", [self.one("ne.add", [self.one("ne.exp", [shifted], {}, op),
                                                           self.const(1.0, self.values[shifted].dtype, op)], {}, op)],
                            {}, op)
        rate = self.one("ne.mul", [softplus, self.one("ne.exp", [a_log], {}, op)], {}, op)
        decay = expanded(self.one("ne.exp", [self.one("ne.mul", [rate, self.const(-1.0, self.values[rate].dtype, op)],
                                                      {}, op)], {}, op))
        decayed = self.one("ne.mul", [st, decay], {}, op, MMGY)
        recalled = self.one("ne.matmul", [k_row, decayed], {}, op, MMGY)
        delta = self.one("ne.mul", [self.one("ne.sub", [v_row, recalled], {}, op, MMGY), beta], {}, op, MMGY)
        updated = self.one("ne.add", [decayed, self.one("ne.matmul", [k_row, delta], {"transpose_x": True}, op,
                                                        MMGY)], {}, op, MMGY)
        read = self.one("ne.reduce_sum", [self.one("ne.mul", [updated, q4], {}, op, MMGY)],
                        {"axes": [2], "keep_dims": True}, op, MMGY)
        self.one("ne.reshape", [read], {"shape": [1, 1, hv, dv]}, op, into=op.results[0])
        if self.values[updated].dtype != self.values[op.results[1]].dtype:
            updated = self.one("soliton.cast", [updated], {"dtype": self.values[op.results[1]].dtype}, op, MMGY)
        self.results[op.results[1]] = updated
        return True

    def weight_as(self, vid, shape):
        v = self.values[vid]
        self.n += 1
        out = ir.Value(f"{vid}.p8bw.{self.n}", tuple(shape), v.dtype, TAPS, v.role, v.const)
        self.values[out.id] = out
        return out.id

    def is_state(self, vid):
        return any(p.value == vid and p.state is not None for p in self.f.args)

    def run(self):
        f = self.f
        for op in f.ops:
            lowered = (op.kind == "soliton.causal_conv1d" and len(op.operands) == 3 and self.conv(op)) or \
                (op.kind == "soliton.gated_delta" and self.recurrence(op))
            if not lowered:
                self.ops.append(op)
        if not self.args:
            return f, {}
        args = [ir.Port(self.args.get(p.value, p.value), p.role, p.state) for p in f.args]
        results = [ir.Port(self.results.get(p.value, p.value), p.role, p.state) for p in f.results]
        out = ir.Function(f.name, f.entry, args, results, f.states, list(self.values.values()), self.ops, f.regions)
        shapes = {p.state.split("[")[0]: tuple(self.values[self.args[q.value]].shape)
                  for p, q in zip(args, f.args, strict=True) if q.value in self.args}
        return substitute(out, out.ops, {}), shapes


def run(module):
    """P8b over every function of the module but the composites' reference functions; every block's DeltaNet states
    take their realized shapes."""
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    functions, shapes = [], {}
    for f in module.functions:
        if f.name in references:
            functions.append(f)
            continue
        g, changed = Decode(f).run()
        functions.append(g)
        shapes.update(changed)
    states = [ir.StateDecl(s.name, s.kind, shapes.get(s.name.split("[")[0], tuple(s.shape)), s.dtype, s.capacity,
                           s.update) for s in module.states]
    out = ir.Module(module.stage, module.metadata, module.functions, module.weights, states, module.templates)
    out = consistent(out, functions)
    used = {op.composite["reference"] for f in out.functions for op in f.ops if op.composite}
    out.functions = [f for f in out.functions if f.entry != "reference" or f.name in used]
    return out
