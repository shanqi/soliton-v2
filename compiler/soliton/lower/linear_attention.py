"""P8b `lower_linear_attention` with P8's DeltaNet states (05-ir-and-passes.md, 06-state.md, 07-linear-attention.md):
M0's formulations (EXP-0012; EXP-0017's `gdn_decode` and `gdn_chunk`). A Gated DeltaNet block holds two states, each
realized for the Neural Engine and overwritten whole:

- the conv window as the 4-tap state (1, K, 1, C), the K inputs of the last real row's output (a (1, C, 1, K − 1)
  window failed, EXP-0012);
- the recurrent state grouped as (1, hk, dk, r·dv), `mmGy`, S'[j, d, r'·dv + v] = S[j·r + r', v, d]: query and key
  head j serves its r value heads, whose states sit side by side.

Decode (S = 1): the step appends its row to the window's last K − 1 and reduces the window against the depthwise
kernel; the recurrence is two rank-4 matmuls and a reduction: Sg = S'·g, δ = (v − k·Sg)·β, S'' = Sg + kᵀ·δ,
y = Σ_d S''·q.

Prefill (S > 1): the conv runs in BC1S over [the window's last K − 1 ; the rows]; the next window is the K rows ending
at the real length, which the host's one-hot selection picks. The recurrence is the chunk-parallel (WY) form over the
S rows: with γ_t the product of the decays up to row t, the state after the chunk is γ_S·S + Σ_s (γ_S/γ_s)·u_s·k_sᵀ and
y_t = γ_t·S·q_t + Σ_{s ≤ t} (γ_t/γ_s)(q_t·k_s)·u_s, where the deltas u solve (I + A)·U = β ⊙ (V − γ ⊙ S·K) with
A[t, s] = β_t·(γ_t/γ_s)·(k_t·k_s) for s < t. The solve is M0's blocked forward substitution (diagonal blocks of the
largest size up to `block` that divides S, inverted row by row; never the product form, EXP-0012). M0 solved for V and
K and applied the state after; taking the state's recall S·k into the right-hand side instead lets every product with
the state run per key head on the mmGy layout, so no transpose moves the state, and the key-head products q·k and k·k
repeat to the value heads. The Neural Engine resolves a matmul's result only to 2^-16 (EXP-0038), and the scores q·k,
q scaled by 1/√dk, sit near that floor while the deltas they weigh reach thousands (P4's v-scale): where q·k nearly
vanishes the output's error was then many times the output. So the scores are taken on c·q and the deltas weighed
divided by c, c = SCORE_SCALE but no more than the recurrent state's scale, the v-scale that put the deltas that far
above fp16's smallest normal: a recurrence P4 left unscaled keeps c = 1, as u / c would flush the deltas it needs.
Padded rows (right padding, from the length on) take β = 0 and log g = 0 from the host's row mask, so they leave the
state unchanged, as mlx-lm's mask keeps it.

With `positions` (the `states` variant of a verify module, for the rollback of speculative decoding: ADR-042,
experiment S-3) a block over S > 1 rows also returns each row's states, as results the host reads: `conv_rows`, the
(1, C, 1, K − 1 + S) rows its windows come from in BC1S, [the window's last K − 1 ; the rows] (row t's window is the K
rows from t, moved into the state's (1, K, 1, C)); and `recurrent_rows`, (1, hk, dk, S·r·dv), row t's state
S_t = γ_t·S + Σ_{s ≤ t} (γ_t/γ_s)·u_s·k_sᵀ in columns [t·r·dv, (t + 1)·r·dv), in the state's own layout, dtype and
scale. A padded row's recurrent state is the last real row's; its window would hold padded inputs, so a reader takes
the window of row min(t, length − 1). The variant writes the last row's recurrent state, the same sum as the plain
chunk's (EXP-0012's rule: every read of the state precedes its write); its conv window is the plain one.

With `decay` "two_part" (ADR-052; EXP-0065's V3) each recurrent state S is held as two fp16 halves: hi, the state as
plain decay holds it, and lo, a state `<name>_lo[i]` of the same shape, dtype and scale; S = hi + lo. The decay applies
as S − c·S with c = 1 − g carried at 2^K from the rate itself (2^K·rate = softplus·(2^K·exp(A_log)), at most
RATE_CAP), so that fp16 resolves c relative to c rather than to 1, where it rounds g to 1 below 1 − g = 2.4e-4: for
rates up to SERIES_TOP c = r(1 − r/2(1 − r/3(… (1 − r/7)))), above them 2^K·(1 − g), blended over [1, 1 + 1/64]. A
step's update U = k⊗δ − c·hi + g·lo enters hi as a TwoSum: s = hi + U, and lo keeps its rounding error err. The value
written back to hi is s + err, which is s bit for bit in fp16 and is computed after every read of hi: a TwoSum that
wrote s itself back read hi after its write, which the Neural Engine refuses (EXP-0012's rule; EXP-0065). Every
other read of the state reads hi + lo, the state itself in float32 and hi bit for bit in fp16 (lo is at most half an
ulp of hi): decode's recall and δ, from g·(hi + lo), and a chunk's recall; decode's output reads the value written. A
chunk applies its decay over its rows, γ_S, in the same form, c_S from the sum of its rows' scaled rates (each at most
SERIES_TOP's, so that the sum stays an fp16 number); its `states` variant returns hi's rows as plain decay does and
writes the last row with γ_S·lo added as a TwoSum, so that its rows stay the written value's ancestors.

The gates β = sigmoid(b) and g = exp(−exp(A_log)·softplus(a + dt_bias)) are computed in float32, as mlx-lm's recurrence
is (it takes sigmoid and softplus in the input dtype), with the composed sigmoid, SiLU and softplus of activations.py
(EXP-0012). EXP-0012's rules hold: a next state is
read by nothing but its write, and the step reads from the value written (prefill recomputes its last conv row and its
last output from the written states: the last real row's, the same value when the chunk is full); every read of an old
state is an ancestor of its write; matmuls are rank 4 on equal batch axes (constants are tiled per head). The one
transpose is prefill's channels-first view of the window's last K − 1 rows. The check is fp32 tolerance, the states
compared through their realizations."""
import dataclasses
import math

from soliton import ir

from . import activations
from .hoist import is_row_mask
from .rewrite import Graph, consistent, restated, stamp, substitute

PASS = "P8b"
TAPS, MMGY, ROWS, HEADS = "taps", "mmgy", "bc1s", "bc1s_heads"
BLOCK = 16
SCORE_SCALE = 2.0 ** 8
DECAYS = ("plain", "two_part")     # how a recurrent state decays (ADR-052): one fp16 state, or hi + lo
K = 8                              # two_part: c and the rate are carried at 2^K (fp16 normal down to rate 2.4e-7)
RATE_CAP = 30000.0                 # two_part: 2^K·rate's bound, below fp16's largest number
SERIES_TOP = 1.0625                # two_part: the series' largest rate; 1 − g above it


def filled(shape, at):
    """A nested list of the given shape whose element at index i is float(at(i))."""
    def build(index, dims):
        return float(at(index)) if not dims else [build((*index, i), dims[1:]) for i in range(dims[0])]
    return build((), tuple(shape))


class DeltaNet:
    def __init__(self, f, block=BLOCK, scales=None, positions=False, decay="plain"):
        if decay not in DECAYS:
            raise ValueError(f"no decay {decay!r}: one of {', '.join(DECAYS)}")
        self.f, self.g, self.block, self.scales, self.positions = f, Graph(f), block, scales or {}, positions
        self.decay = decay
        self.values, self.ops, self.n = dict(self.g.values), [], 0
        self.args, self.results, self.selects, self.masks = {}, {}, {}, {}
        self.rows = []                                  # (value, role): each row's states, with `positions`
        self.lo = {}                                    # two_part: a standard state → (its lo argument, lo written)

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

    def const(self, x, origin, shape=(), dtype="fp32"):
        """A constant at full precision (a scalar one is weak in the ne rules)."""
        self.n += 1
        v = ir.Value(f"{origin.id}.p8bc.{self.n}", tuple(shape), dtype, const={"inline": x})
        self.values[v.id] = v
        return v.id

    def filled(self, shape, at, origin):
        """An inline float32 constant of the given shape whose element at index i is at(i)."""
        return self.const(filled(shape, at), origin, shape)

    def state_arg(self, std, shape, dtype, layout):
        """The realized argument standing for the standard state argument `std`."""
        if std not in self.args:
            self.args[std] = self.new(shape, dtype, layout, std)
        return self.args[std]

    def lo_arg(self, std, shape, dtype, layout):
        """two_part: the argument holding the low half of the standard state `std`, of its realized shape."""
        if std not in self.lo:
            self.lo[std] = [self.new(shape, dtype, layout, f"{std}.lo"), None]
        return self.lo[std][0]

    def complement(self, rate_s, g, origin, layout="std"):
        """two_part: 2^K·(1 − g) to fp16's relative precision, from the rate carried at 2^K (`rate_s`, at most
        RATE_CAP) and g = exp(−rate) itself: the series r·(1 − r/2·(1 − r/3·(… (1 − r/7)))) for rates up to
        SERIES_TOP (truncated at r^8/8!, under 4e-5 of c), 2^K·(1 − g) above them, blended over [1, 1 + 1/64] as
        (1 − m)·series + m·(1 − g), which is exactly the second where m = 1."""
        one, c = self.one, (lambda x: self.const(x, origin))
        r = one("ne.mul", [one("ne.minimum", [rate_s, c(SERIES_TOP * 2.0 ** K)], {}, origin, layout), c(2.0 ** -K)],
                {}, origin, layout)
        t = one("ne.sub", [c(1.0), one("ne.mul", [r, c(1 / 7)], {}, origin, layout)], {}, origin, layout)
        for k in (6, 5, 4, 3, 2):
            t = one("ne.sub", [c(1.0), one("ne.mul", [one("ne.mul", [r, c(1 / k)], {}, origin, layout), t], {}, origin,
                                            layout)], {}, origin, layout)
        series = one("ne.mul", [rate_s, t], {}, origin, layout)
        direct = one("ne.mul", [one("ne.sub", [c(1.0), g], {}, origin, layout), c(2.0 ** K)], {}, origin, layout)
        ramp = one("ne.mul", [one("ne.sub", [rate_s, c(2.0 ** K)], {}, origin, layout), c(64 / 2.0 ** K)], {}, origin,
                   layout)
        m = one("ne.minimum", [one("ne.maximum", [ramp, c(0.0)], {}, origin, layout), c(1.0)], {}, origin, layout)
        rest = one("ne.sub", [c(1.0), m], {}, origin, layout)
        return one("ne.add", [one("ne.mul", [rest, series], {}, origin, layout),
                              one("ne.mul", [m, direct], {}, origin, layout)], {}, origin, layout)

    def two_sum(self, a, b, origin, layout):
        """(s, err): s = a + b rounded and err its rounding error, exactly, in any rounding to nearest (Knuth's
        TwoSum: no order between |a| and |b| assumed)."""
        one = self.one
        s = one("ne.add", [a, b], {}, origin, layout)
        bb = one("ne.sub", [s, a], {}, origin, layout)
        err = one("ne.add", [one("ne.sub", [a, one("ne.sub", [s, bb], {}, origin, layout)], {}, origin, layout),
                             one("ne.sub", [b, bb], {}, origin, layout)], {}, origin, layout)
        return s, err

    def two_part_write(self, hi, u, state, lo_st, origin):
        """two_part: the next (hi, lo) for hi + U, hi read from the state: (s, err) = TwoSum(hi, U), hi's next value
        s + err (s in fp16, computed after every read of hi), lo's err. Returns hi's written value."""
        s, err = self.two_sum(hi, u, origin, MMGY)
        written = self.as_state(self.one("ne.add", [s, err], {}, origin, MMGY), state, origin, MMGY)
        self.lo[state][1] = self.as_state(err, state, origin, MMGY)
        return written

    def emitter(self, origin, layout="std"):
        """(emit, const) for the composed activations."""
        return (lambda kind, operands, attrs: self.one(kind, operands, attrs, origin, layout),
                lambda x: self.const(x, origin))

    def only_state_reads(self, op, state):
        """Whether `state` is read by op alone and op's next state by nothing but the result that writes it back: the
        pass replaces both values with their realizations."""
        nxt, name = op.results[1], next(p.state for p in self.f.args if p.value == state)
        return self.g.readers.get(state) == [op] and not self.g.readers.get(nxt) and \
            [p.state for p in self.f.results if p.value == nxt] == [name]

    def as_state(self, vid, state, origin, layout):
        """vid in the state's dtype: the value written back, from which the step also reads (a new state needs a
        consumer besides its write, EXP-0012)."""
        want = self.values[state].dtype
        return vid if self.values[vid].dtype == want else self.one("soliton.cast", [vid], {"dtype": want}, origin,
                                                                   layout)

    def bc(self, std, origin):
        """The BC1S form of a standard per-row value: (1, S, C) → (1, C, 1, S), (1, S, H) → (1, H, 1, S) and
        (1, S, H, D) → (1, H, D, S); the clean-up cancels it against P6's bridge out."""
        if len(self.values[std].shape) == 4:
            return self.one("ne.transpose", [std], {"perm": [0, 2, 3, 1]}, origin, HEADS)
        _, s, c = self.values[std].shape
        moved = self.one("ne.transpose", [std], {"perm": [0, 2, 1]}, origin)
        return self.one("ne.reshape", [moved], {"shape": [1, c, 1, s]}, origin, ROWS)

    def back(self, bc, std, origin):
        """Defines the standard value `std` from its BC1S form, cast to std's dtype first so that the clean-up cancels
        the move against P6's bridge in."""
        want = self.values[std].dtype
        if self.values[bc].dtype != want:
            bc = self.one("soliton.cast", [bc], {"dtype": want}, origin, self.values[bc].layout)
        if len(self.values[std].shape) == 4:
            return self.one("ne.transpose", [bc], {"perm": [0, 3, 1, 2]}, origin, into=std)
        _, s, c = self.values[std].shape
        flat = self.one("ne.reshape", [bc], {"shape": [1, c, s]}, origin)
        return self.one("ne.transpose", [flat], {"perm": [0, 2, 1]}, origin, into=std)

    def fp32(self, vid, origin):
        """vid in float32, as mlx-lm's recurrence computes."""
        return vid if self.values[vid].dtype == "fp32" else \
            self.one("soliton.cast", [vid], {"dtype": "fp32"}, origin, self.values[vid].layout)

    def expanded(self, gate, hk, r, dv, origin):
        """A per-value-head gate (hv values) as (1, hk, 1, r·dv), matching the mmGy layout."""
        heads = self.one("ne.reshape", [gate], {"shape": [1, hk, r, 1]}, origin, MMGY)
        wide = self.one("ne.mul", [heads, self.filled((1, 1, 1, dv), lambda i: 1, origin)], {}, origin, MMGY)
        return self.one("ne.reshape", [wide], {"shape": [1, hk, 1, r * dv]}, origin, MMGY)

    def repeat(self, x, r, origin):
        """A key-head value (1, hk, m, n) for the value heads, (1, hk·r, m, n): value head j·r + r' reads key head j."""
        if r == 1:
            return x
        _, hk, m, n = self.values[x].shape
        flat = self.one("ne.reshape", [x], {"shape": [1, hk, 1, m * n]}, origin, HEADS)
        wide = self.one("ne.concat", [flat] * r, {"axis": 2}, origin, HEADS)
        return self.one("ne.reshape", [wide], {"shape": [1, hk * r, m, n]}, origin, HEADS)

    def tiled(self, m, heads, origin):
        """The (1, 1, S, S) constant m for each of `heads` heads: matmul operands take equal batch axes, as the
        Neural Engine runs them (EXP-0012); the product of two constants folds when the function is converted."""
        return self.one("ne.mul", [self.filled((1, heads, 1, 1), lambda i: 1, origin), m], {}, origin, HEADS)

    def row_mask(self, lengths, s, origin):
        """The host's (1, 1, 1, S) float32 row mask: 1 for the real rows, 0 for the padding (P3's, when it made one in
        float32)."""
        if (lengths, s) not in self.masks:
            made = next((op.results[0] for op in self.f.ops if op.kind == "host.row_mask" and op.operands == [lengths]
                         and op.attrs.get("chunk") == s and op.attrs.get("dtype") == "fp32"), None)
            self.masks[lengths, s] = made or self.one("host.row_mask", [lengths], {"chunk": s, "dtype": "fp32"}, origin)
        return self.masks[lengths, s]

    def conv(self, op):
        x, window, w, *select = op.operands
        if not self.is_state(window) or not self.only_state_reads(op, window) or not self.g.weight(w):
            return False                                       # the kernel is declared in its consumers' layouts
        if self.values[x].shape[1] == 1 and not select:
            return self.conv_step(op)
        return bool(select) and self.values[x].shape[1] > 1 and self.conv_rows(op)

    def conv_step(self, op):
        """causal_conv1d at S = 1 over the 4-tap window state."""
        x, window, w = op.operands
        _, _, c = self.values[x].shape
        taps = self.values[window].shape[1] + 1
        state = self.state_arg(window, (1, taps, 1, c), self.values[window].dtype, TAPS)
        row = self.one("ne.reshape", [x], {"shape": [1, 1, 1, c]}, op)
        kept = self.one("ne.slice", [state], {"begin": [0, 1, 0, 0], "end": [1, taps, 1, c]}, op, TAPS)
        win = self.as_state(self.one("ne.concat", [kept, row], {"axis": 1}, op, TAPS), state, op, TAPS)
        kernel = self.weight_as(w, (1, taps, 1, c), perm=[1, 0, 2])          # the stored (C, K, 1), transposed
        total = self.one("ne.reduce_sum", [self.one("ne.mul", [win, kernel], {}, op, TAPS)],
                         {"axes": [1], "keep_dims": True}, op)
        act = activations.silu(*self.emitter(op), total) if op.attrs.get("activation") == "silu" else total
        self.one("ne.reshape", [act], {"shape": [1, 1, c]}, op, into=op.results[0])
        self.results[op.results[1]] = win
        return True

    def conv_rows(self, op):
        """causal_conv1d over S > 1 rows in BC1S, the next window picked by the host's selection."""
        x, window, w, select = op.operands
        _, s, c = self.values[x].shape
        k_minus = self.values[window].shape[1]
        taps = k_minus + 1
        picked = self.g.producer.get(select)
        if picked is None or picked.kind != "host.conv_select" or picked.attrs.get("taps", k_minus) != k_minus:
            return False
        state = self.state_arg(window, (1, taps, 1, c), self.values[window].dtype, TAPS)
        kept = self.one("ne.slice", [state], {"begin": [0, 1, 0, 0], "end": [1, taps, 1, c]}, op, TAPS)
        old = self.one("ne.transpose", [kept], {"perm": [0, 3, 2, 1]}, op, ROWS)            # (1, C, 1, K − 1)
        win = self.one("ne.concat", [old, self.bc(x, op)], {"axis": 3}, op, ROWS)          # (1, C, 1, K − 1 + S)
        if self.positions:
            self.rows.append((self.as_state(win, state, op, ROWS), "conv_rows"))
        inputs = self.one("ne.concat", [self.one("ne.slice", [win], {"begin": [0, 0, 0, j], "end": [1, c, 1, j + s]},
                                                 op, ROWS) for j in range(taps)], {"axis": 2}, op, ROWS)
        kernel = self.weight_as(w, (1, c, taps, 1), layout=ROWS)                          # the stored (C, K, 1)
        rows = self.one("ne.reduce_sum", [self.one("ne.mul", [inputs, kernel], {}, op, ROWS)],
                        {"axes": [2], "keep_dims": True}, op, ROWS)                       # row t from its K inputs
        key = (picked.operands[0], k_minus, s, picked.attrs.get("dtype"))
        if key not in self.selects:
            self.selects[key] = self.one("host.conv_select", [picked.operands[0]], {**picked.attrs, "taps": taps}, op)
        flat = self.one("ne.reshape", [win], {"shape": [1, 1, c, k_minus + s]}, op, ROWS)
        chosen = self.one("ne.matmul", [self.selects[key], flat], {"transpose_x": True, "transpose_y": True}, op,
                          TAPS)                                                           # (1, 1, K, C)
        written = self.as_state(self.one("ne.reshape", [chosen], {"shape": [1, taps, 1, c]}, op, TAPS), state, op,
                                TAPS)
        kernel_taps = self.weight_as(w, (1, taps, 1, c), perm=[1, 0, 2])                # as decode reads it
        last = self.one("ne.reduce_sum", [self.one("ne.mul", [written, kernel_taps], {}, op, TAPS)],
                        {"axes": [1], "keep_dims": True}, op, TAPS)
        rows = self.one("ne.concat", [self.one("ne.slice", [rows], {"begin": [0, 0, 0, 0], "end": [1, c, 1, s - 1]}, op,
                                               ROWS),
                                      self.one("ne.reshape", [last], {"shape": [1, c, 1, 1]}, op, ROWS)],
                        {"axis": 3}, op, ROWS)
        act = activations.silu(*self.emitter(op, ROWS), rows) if op.attrs.get("activation") == "silu" else rows
        self.back(act, op.results[0], op)
        self.results[op.results[1]] = written
        return True

    def recurrence(self, op):
        q, k, v, a, b, a_log, dt_bias, state, *mask = op.operands
        if not self.is_state(state) or not self.only_state_reads(op, state) or \
                op.attrs.get("state_layout", "B,Hv,Dv,Dk") != "B,Hv,Dv,Dk":
            return False
        if self.values[q].shape[1] == 1:
            return not mask and self.step(op)
        return self.chunk(op)

    def step(self, op):
        """gated_delta at S = 1 over the mmGy state."""
        q, k, v, a, b, a_log, dt_bias, state = op.operands
        _, _, hk, dk = self.values[q].shape
        hv, dv = self.values[v].shape[2:]
        r = hv // hk
        st = self.state_arg(state, (1, hk, dk, r * dv), self.values[state].dtype, MMGY)
        a, b = self.fp32(a, op), self.fp32(b, op)                     # the recurrence is float32 in mlx-lm
        q4 = self.one("ne.reshape", [q], {"shape": [1, hk, dk, 1]}, op, MMGY)
        k_row = self.one("ne.reshape", [k], {"shape": [1, hk, 1, dk]}, op, MMGY)
        v_row = self.one("ne.reshape", [v], {"shape": [1, hk, 1, r * dv]}, op, MMGY)
        beta = self.expanded(activations.sigmoid(*self.emitter(op), b), hk, r, dv, op)
        softplus = activations.softplus(*self.emitter(op), self.one("ne.add", [a, dt_bias], {}, op))
        e_a = self.one("ne.exp", [a_log], {}, op)
        rate = self.one("ne.mul", [softplus, e_a], {}, op)
        g = self.one("ne.exp", [self.one("ne.mul", [rate, self.const(-1.0, op)], {}, op)], {}, op)
        decay = self.expanded(g, hk, r, dv, op)
        lo_st = self.lo_arg(state, (1, hk, dk, r * dv), self.values[state].dtype, MMGY) \
            if self.decay == "two_part" else None
        whole = st if lo_st is None else self.one("ne.add", [st, lo_st], {}, op, MMGY)   # hi + lo: hi itself in fp16
        decayed = self.one("ne.mul", [whole, decay], {}, op, MMGY)
        recalled = self.one("ne.matmul", [k_row, decayed], {}, op, MMGY)
        delta = self.one("ne.mul", [self.one("ne.sub", [v_row, recalled], {}, op, MMGY), beta], {}, op, MMGY)
        outer = self.one("ne.matmul", [k_row, delta], {"transpose_x": True}, op, MMGY)
        if lo_st is not None:
            scaled = self.one("ne.mul", [softplus, self.one("ne.mul", [e_a, self.const(2.0 ** K, op)], {}, op)], {},
                              op)                                     # 2^K·exp(A_log) folds with the weight
            rate_s = self.one("ne.minimum", [scaled, self.const(RATE_CAP, op)], {}, op)
            c = self.expanded(self.complement(rate_s, g, op), hk, r, dv, op)          # 2^K·(1 − g)
            hc = self.one("ne.mul", [self.one("ne.mul", [st, self.const(2.0 ** -K, op)], {}, op, MMGY), c], {}, op,
                          MMGY)                                       # c·hi
            u = self.one("ne.add", [self.one("ne.sub", [outer, hc], {}, op, MMGY),
                                    self.one("ne.mul", [lo_st, decay], {}, op, MMGY)], {}, op, MMGY)
            written = self.two_part_write(st, u, state, lo_st, op)
        else:
            written = self.as_state(self.one("ne.add", [decayed, outer], {}, op, MMGY), state, op, MMGY)
        read = self.one("ne.reduce_sum", [self.one("ne.mul", [written, q4], {}, op, MMGY)],
                        {"axes": [2], "keep_dims": True}, op, MMGY)
        self.one("ne.reshape", [read], {"shape": [1, 1, hv, dv]}, op, into=op.results[0])
        self.results[op.results[1]] = written
        return True

    def gates(self, op, a, b, a_log, dt_bias, real):
        """β, log g and (two_part, else None) each row's 2^K·rate, at most SERIES_TOP's so that a chunk's sum of them
        stays an fp16 number, for S rows, (1, hv, 1, S) in float32, zero on the rows `real` (the row mask) leaves
        out."""
        hv = self.values[a_log].shape[0]
        emit, const = self.emitter(op, HEADS)
        a, b = (self.fp32(self.bc(t, op), op) for t in (a, b))
        bias, log_rate = (self.weight_as(t, (1, hv, 1, 1), layout=HEADS) for t in (dt_bias, a_log))
        beta = activations.sigmoid(emit, const, b)
        softplus = activations.softplus(emit, const, emit("ne.add", [a, bias], {}))
        e_a = emit("ne.exp", [log_rate], {})
        log_g = emit("ne.mul", [emit("ne.mul", [softplus, e_a], {}), const(-1.0)], {})
        scaled = None
        if self.decay == "two_part":
            scaled = emit("ne.minimum", [emit("ne.mul", [softplus, emit("ne.mul", [e_a, const(2.0 ** K)], {})], {}),
                                         const(SERIES_TOP * 2.0 ** K)], {})
        if real is None:
            return beta, log_g, scaled
        return (emit("ne.mul", [beta, real], {}), emit("ne.mul", [log_g, real], {}),
                None if scaled is None else emit("ne.mul", [scaled, real], {}))

    def chunk(self, op):
        """gated_delta over S > 1 rows: the WY form on the mmGy layout."""
        q, k, v, a, b, a_log, dt_bias, state, *mask = op.operands
        _, s, hk, dk = self.values[q].shape
        hv, dv = self.values[v].shape[2:]
        r, block = hv // hk, max(b for b in range(1, min(self.block, s) + 1) if s % b == 0)   # it divides the chunk
        lengths = next((p.value for p in self.f.args if p.role == "lengths"), None)
        if not (self.g.weight(a_log) and self.g.weight(dt_bias)) or \
                (mask and (lengths is None or not is_row_mask(self.g, mask[0], lengths, s))):
            return False
        one = self.one
        st = self.state_arg(state, (1, hk, dk, r * dv), self.values[state].dtype, MMGY)
        qh, kh, vh = (self.bc(t, op) for t in (q, k, v))                     # (1, hk, dk, S), (1, hv, dv, S)
        beta, log_g, scaled = self.gates(op, a, b, a_log, dt_bias, self.row_mask(lengths, s, op) if mask else None)
        incl = self.filled((1, 1, s, s), lambda i: i[3] <= i[2], op)                    # s ≤ t
        below = self.filled((1, 1, s, s), lambda i: i[3] < i[2], op)                    # s < t
        incl_h, below_h = self.tiled(incl, hv, op), self.tiled(below, hv, op)
        gamma = one("ne.exp", [one("ne.matmul", [log_g, incl_h], {"transpose_y": True}, op, HEADS)], {}, op,
                    HEADS)                                                    # γ_t = exp Σ_{r ≤ t} log g_r
        gamma_s = one("ne.slice", [gamma], {"begin": [0, 0, 0, s - 1], "end": [1, hv, 1, s]}, op, HEADS)
        to_end = one("ne.exp", [one("ne.matmul", [log_g, below_h], {}, op, HEADS)], {}, op, HEADS)    # γ_S / γ_s
        spans = one("ne.matmul", [incl_h, one("ne.mul", [one("ne.reshape", [log_g], {"shape": [1, hv, s, 1]}, op,
                                                             HEADS), below], {}, op, HEADS)], {}, op, HEADS)
        decays = one("ne.mul", [one("ne.exp", [spans], {}, op, HEADS), incl], {}, op, HEADS)      # γ_t / γ_s, s ≤ t
        keys = self.repeat(one("ne.matmul", [kh, kh], {"transpose_x": True}, op, HEADS), r, op)    # k_t · k_s
        scale = self.scales.get(next(p.state for p in self.f.args if p.value == state), 1.0)
        c = 2.0 ** math.floor(math.log2(min(SCORE_SCALE, max(scale, 1.0))))   # a power of two: the scaling is exact
        scaled_q = qh if c == 1 else one("ne.mul", [qh, self.const(c, op)], {}, op, HEADS)
        scores = self.repeat(one("ne.matmul", [scaled_q, kh], {"transpose_x": True}, op, HEADS), r,
                             op)                                              # c · q_t · k_s
        coupling = one("ne.mul", [one("ne.mul", [keys, one("ne.mul", [decays, below], {}, op, HEADS)], {}, op, HEADS),
                                  one("ne.reshape", [beta], {"shape": [1, hv, s, 1]}, op, HEADS)], {}, op, HEADS)
        lo_st = self.lo_arg(state, (1, hk, dk, r * dv), self.values[state].dtype, MMGY) \
            if self.decay == "two_part" else None
        whole = st if lo_st is None else one("ne.add", [st, lo_st], {}, op, MMGY)   # hi + lo: hi itself in fp16
        recall = one("ne.matmul", [whole, one("ne.concat", [qh, kh], {"axis": 3}, op, HEADS)], {"transpose_x": True},
                     op, MMGY)                                                # S·q_t and S·k_t, (1, hk, r·dv, 2S)
        halves = (one("ne.slice", [recall], {"begin": [0, 0, 0, i * s], "end": [1, hk, r * dv, (i + 1) * s]}, op,
                      MMGY) for i in (0, 1))
        read_q, read_k = (one("ne.reshape", [h], {"shape": [1, hv, dv, s]}, op, HEADS) for h in halves)
        rhs = one("ne.mul", [one("ne.sub", [vh, one("ne.mul", [read_k, gamma], {}, op, HEADS)], {}, op, HEADS), beta],
                  {}, op, HEADS)
        u = self.solve(coupling, rhs, block, op)                              # (1, hv, dv, S)
        weighed = u if c == 1 else one("ne.mul", [u, self.const(1 / c, op)], {}, op, HEADS)      # u / c
        y = one("ne.add", [one("ne.mul", [read_q, gamma], {}, op, HEADS),
                           one("ne.matmul", [weighed, one("ne.mul", [scores, decays], {}, op, HEADS)],
                               {"transpose_y": True}, op, HEADS)], {}, op, HEADS)
        if self.positions:              # the state written is the last row's, so every read of the state precedes it
            rows = self.row_states(st, kh, u, gamma, decays, r, op)
            updated = one("ne.slice", [rows], {"begin": [0, 0, 0, (s - 1) * r * dv], "end": [1, hk, dk, s * r * dv]},
                          op, MMGY)
            self.rows.append((self.as_state(rows, state, op, MMGY), "recurrent_rows"))
            if lo_st is None:
                written = self.as_state(updated, state, op, MMGY)
            else:                       # the last row, γ_S·lo added: its rows stay the written value's ancestors
                lo_decayed = one("ne.mul", [lo_st, self.expanded(gamma_s, hk, r, dv, op)], {}, op, MMGY)
                written = self.two_part_write(updated, lo_decayed, state, lo_st, op)
        else:
            grouped = one("ne.reshape", [one("ne.mul", [u, to_end], {}, op, HEADS)], {"shape": [1, hk, r * dv, s]},
                          op, MMGY)
            decay_s = self.expanded(gamma_s, hk, r, dv, op)                  # γ_S, (1, hk, 1, r·dv)
            if lo_st is None:
                kept = one("ne.mul", [st, decay_s], {}, op, MMGY)
                added = one("ne.matmul", [kh, grouped], {"transpose_y": True}, op, MMGY)
                written = self.as_state(one("ne.add", [kept, added], {}, op, MMGY), state, op, MMGY)
            else:                       # c_S = 1 − γ_S from the rows' summed rates, as decode takes c from one rate
                added = one("ne.matmul", [kh, grouped], {"transpose_y": True}, op, MMGY)
                total = one("ne.reduce_sum", [scaled], {"axes": [3], "keep_dims": True}, op, HEADS)
                c_s = self.expanded(self.complement(total, gamma_s, op, HEADS), hk, r, dv, op)
                hc = one("ne.mul", [one("ne.mul", [st, self.const(2.0 ** -K, op)], {}, op, MMGY), c_s], {}, op, MMGY)
                u_s = one("ne.add", [one("ne.sub", [added, hc], {}, op, MMGY),
                                     one("ne.mul", [lo_st, decay_s], {}, op, MMGY)], {}, op, MMGY)
                written = self.two_part_write(st, u_s, state, lo_st, op)
        q_last = one("ne.slice", [qh], {"begin": [0, 0, 0, s - 1], "end": [1, hk, dk, s]}, op, HEADS)
        y_last = one("ne.reduce_sum", [one("ne.mul", [written, q_last], {}, op, MMGY)],
                     {"axes": [2], "keep_dims": True}, op, MMGY)             # the last row from the written state
        y = one("ne.concat", [one("ne.slice", [y], {"begin": [0, 0, 0, 0], "end": [1, hv, dv, s - 1]}, op, HEADS),
                              one("ne.reshape", [y_last], {"shape": [1, hv, dv, 1]}, op, HEADS)], {"axis": 3}, op,
                HEADS)
        self.back(y, op.results[0], op)
        self.results[op.results[1]] = written
        return True

    def row_states(self, st, kh, u, gamma, decays, r, op):
        """Every row's state, (1, hk, dk, S·r·dv): row t's in columns [t·r·dv, (t + 1)·r·dv), γ_t·S plus
        Σ_{s ≤ t} (γ_t/γ_s)·u_s·k_sᵀ (the decays γ_t/γ_s are zero for s > t), the written state's sum at t = S − 1.
        One matmul per key head takes every row's deltas side by side, as the plain chunk's takes the last row's;
        nothing moves the state."""
        one = self.one
        _, hk, dk, width = self.values[st].shape
        _, hv, dv, s = self.values[u].shape
        weighed = [one("ne.reshape", [one("ne.mul", [u, one("ne.slice", [decays], {"begin": [0, 0, t, 0],
                                                                                   "end": [1, hv, t + 1, s]}, op,
                                                           HEADS)], {}, op, HEADS)], {"shape": [1, hk, width, s]}, op,
                       MMGY) for t in range(s)]                                   # u_s·(γ_t/γ_s), by key head
        decay = [self.expanded(one("ne.slice", [gamma], {"begin": [0, 0, 0, t], "end": [1, hv, 1, t + 1]}, op, HEADS),
                               hk, r, dv, op) for t in range(s)]                  # γ_t, (1, hk, 1, r·dv)
        kept = one("ne.mul", [one("ne.concat", [st] * s, {"axis": 3}, op, MMGY),
                              one("ne.concat", decay, {"axis": 3}, op, MMGY)], {}, op, MMGY)
        added = one("ne.matmul", [kh, one("ne.concat", weighed, {"axis": 2}, op, MMGY)], {"transpose_y": True}, op,
                    MMGY)                                                         # (1, hk, dk, S·r·dv)
        return one("ne.add", [kept, added], {}, op, MMGY)

    def solve(self, a, rhs, block, origin):
        """U as columns (1, h, dv, S) for (I + A)·U = R in rows, that is Uᵀ = Rᵀ·(I + A)⁻ᵀ: the diagonal blocks'
        inverses by forward substitution over their rows, all blocks at once, then block forward substitution down
        the chunk (M0's `blockrows`, EXP-0012)."""
        one = self.one
        _, h, dv, s = self.values[rhs].shape
        n = s // block
        diagonal = [one("ne.slice", [a], {"begin": [0, 0, j * block, j * block],
                                          "end": [1, h, (j + 1) * block, (j + 1) * block]}, origin, HEADS)
                    for j in range(n)]
        blocks = diagonal[0] if n == 1 else one("ne.concat", diagonal, {"axis": 1}, origin, HEADS)   # (1, n·h, b, b)
        def unit(i):
            return self.filled((1, 1, 1, block), lambda x: x[3] == i, origin)
        rows = [self.tiled(unit(0), n * h, origin)]
        for i in range(1, block):                  # row i of (I + A_jj)⁻¹ is e_i − A_jj[i, :i] · (the rows above)
            above = rows[0] if i == 1 else one("ne.concat", rows, {"axis": 2}, origin, HEADS)
            part = one("ne.slice", [blocks], {"begin": [0, 0, i, 0], "end": [1, n * h, i + 1, i]}, origin, HEADS)
            rows.append(one("ne.sub", [unit(i), one("ne.matmul", [part, above], {}, origin, HEADS)], {}, origin,
                            HEADS))
        inverse = rows[0] if block == 1 else one("ne.concat", rows, {"axis": 2}, origin, HEADS)
        done = []
        for j in range(n):
            lo, hi = j * block, (j + 1) * block
            part = one("ne.slice", [rhs], {"begin": [0, 0, 0, lo], "end": [1, h, dv, hi]}, origin, HEADS)
            if j:
                solved = done[0] if j == 1 else one("ne.concat", done, {"axis": 3}, origin, HEADS)
                left = one("ne.slice", [a], {"begin": [0, 0, lo, 0], "end": [1, h, hi, lo]}, origin, HEADS)
                part = one("ne.sub", [part, one("ne.matmul", [solved, left], {"transpose_y": True}, origin, HEADS)], {},
                           origin, HEADS)
            inv = inverse if n == 1 else one("ne.slice", [inverse], {"begin": [0, j * h, 0, 0],
                                                                     "end": [1, (j + 1) * h, block, block]}, origin,
                                             HEADS)
            done.append(one("ne.matmul", [part, inv], {"transpose_y": True}, origin, HEADS))
        return done[0] if n == 1 else one("ne.concat", done, {"axis": 3}, origin, HEADS)

    def weight_as(self, vid, shape, perm=None, layout=TAPS):
        """Weight constant vid declared in its consumer's layout: the stored array transposed by `perm`, then with
        unit axes added to `shape` (packaging builds it so; no run-time op moves it)."""
        v = self.values[vid]
        self.n += 1
        const = {**v.const, **({"perm": list(perm)} if perm else {})}
        out = ir.Value(f"{vid}.p8bw.{self.n}", tuple(shape), v.dtype, layout, v.role, const)
        self.values[out.id] = out
        return out.id

    def is_state(self, vid):
        return any(p.value == vid and p.state is not None for p in self.f.args)

    def run(self):
        f = self.f
        for op in f.ops:
            lowered = (op.kind == "soliton.causal_conv1d" and self.conv(op)) or \
                (op.kind == "soliton.gated_delta" and self.recurrence(op))
            if not lowered:
                self.ops.append(op)
        if not self.args:
            return f, {}
        args, results, names = [], [], list(f.states)
        for p in f.args:                                # each two_part state's low half right after it
            args.append(ir.Port(self.args.get(p.value, p.value), p.role, p.state))
            if p.value in self.lo:
                args.append(ir.Port(self.lo[p.value][0], f"{p.role}_lo", low_half(p.state)))
                if low_half(p.state) not in names:
                    names.insert(names.index(p.state) + 1 if p.state in names else len(names), low_half(p.state))
        for p in f.results:
            results.append(ir.Port(self.results.get(p.value, p.value), p.role, p.state))
            std = next((q.value for q in f.args if p.state is not None and q.state == p.state), None)
            if std in self.lo:
                results.append(ir.Port(self.lo[std][1], p.role.replace("_out", "_lo_out"), low_half(p.state)))
        results += [ir.Port(v, role) for v, role in self.rows]
        out = ir.Function(f.name, f.entry, args, results, names, list(self.values.values()), self.ops, f.regions)
        states = {q.state: tuple(self.values[self.args[q.value]].shape) for q in f.args if q.value in self.args}
        states.update({low_half(q.state): states[q.state] for q in f.args if q.value in self.lo})
        return substitute(out, out.ops, {}), states


def low_half(state):
    """two_part: the state holding the low half of `state`: `recurrent[3]` → `recurrent_lo[3]`."""
    base, _, rest = state.partition("[")
    return f"{base}_lo[{rest}"


def declared_halves(module, changed):
    """The module's StateDecls with each two_part state's low half declared beside its high half, as the high half's
    copy (kind, dtype, capacity, update, scale): `changed` names them as restated() takes it, a template function's
    ports naming its first instance's states."""
    have = {s.name: s for s in module.states}
    added = []
    for name, states in changed.items():
        template = next((t for t in module.templates if t.function == name), None)
        blocks = [i.name.removeprefix("layer") for i in template.instances] if template else [None]
        for state in states:
            base = state.split("[")[0]
            if not base.endswith("_lo"):
                continue
            for j in blocks:
                lo = state if j is None else f"{base}[{j}]"
                hi = lo.replace("_lo[", "[")
                if lo not in have and hi in have:
                    have[lo] = dataclasses.replace(have[hi], name=lo)
                    added.append(have[lo])
    return [*module.states, *added]


def run(module, block=BLOCK, positions=False, decay="plain"):
    """P8b over every function of the module but the composites' reference functions, prefill's solve in diagonal
    blocks of up to `block` rows; every block's DeltaNet states take their realized shapes, and reference functions no
    composite names any more go. Each recurrent state's `scale` (P4's) bounds its chunk's score scale. With
    `positions`, a block over S > 1 rows also returns each row's states (`conv_rows`, `recurrent_rows`). With `decay`
    "two_part" every recurrent state gains its low half, declared as its copy, and the module's metadata records the
    decay under `lowering`."""
    if decay not in DECAYS:
        raise ValueError(f"no decay {decay!r}: one of {', '.join(DECAYS)}")
    references = {op.composite["reference"] for f in module.functions for op in f.ops if op.composite}
    scales = {s.name: s.scale for s in module.states}
    functions, changed = [], {}
    for f in module.functions:
        if f.name in references:
            functions.append(f)
            continue
        g, states = DeltaNet(f, block, scales, positions, decay).run()
        functions.append(g)
        if states:
            changed[f.name] = states
    declared = ir.Module(module.stage, module.metadata, module.functions, module.weights,
                         declared_halves(module, changed), module.templates)
    halves = any("_lo[" in name for states in changed.values() for name in states)
    metadata = {**module.metadata, "lowering": {**module.metadata.get("lowering", {}), "decay": decay}} if halves \
        else module.metadata                            # a module without a recurrence records none
    out = ir.Module(module.stage, metadata, module.functions, module.weights, restated(declared, changed),
                    module.templates)
    out = consistent(out, functions)
    used = {op.composite["reference"] for f in out.functions for op in f.ops if op.composite}
    out.functions = [f for f in out.functions if f.entry != "reference" or f.name in used]
    return out
