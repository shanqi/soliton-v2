"""Composed activations for the Neural Engine (07-linear-attention.md, EXP-0012; M0's `sig_acc`, `silu_acc` and
`softplus_acc` in EXP-0017's `sblib.py`; the sigmoid's form EXP-0065's V1b). The native sigmoid, SiLU and softplus are
inaccurate on the Neural Engine in their negative tails, and exp(−x) and log(1 + exp(x)) overflow fp16 beyond
|x| ≈ 11, so the lowering passes emit forms whose exponentials never see a positive argument:

- sigmoid(x) = max(e, m) / (1 + e), with x clipped to [−60, 60] (where fp16's sigmoid is already 0 or 1),
  e = exp(−|x|) and m a step at 0 made of two ramps, min(1024 · min(max(1024 · x, 0), 1), 1): m is 0 for x ≤ 0
  and 1 for x ≥ 2^-20, so the form is exp(x) / (1 + exp(x)) below 0 and 1 / (1 + exp(−x)) above, exact in both
  tails with nothing clamped. Between 0 and 2^-20, below every normal fp16 number, it gives sigmoid(−x), within
  x / 2 of the value. (The lowering held sigmoid(−11) ≈ 1.7e-5 below −11 before; EXP-0065.)
- silu(x) = x · max(e, m) / (1 + e), the same terms;
- softplus(x) = max(x, 0) + log1p(exp(−|x|)), with log1p(u) = 2·artanh(u / (2 + u)) by its odd series. M0 took four
  terms, which suffice in fp16; seven (to s¹³) keep it within 1e-8 in fp32, so the interpreter checks stay tight.

Every constant is a normal fp16 number. `emit(kind, operands, attrs)` makes one op and returns its result; `const(x)`
a full-precision scalar constant (weak in the ne rules)."""

CLIP = 60.0          # exp(-60) is 0 in fp16, and 1024 · 60 = 61,440 still fits it
RAMP = 1024.0
SERIES = (1 / 3, 1 / 5, 1 / 7, 1 / 9, 1 / 11, 1 / 13)


def _logistic(emit, const, x):
    """The sigmoid's numerator max(e, m) and denominator 1 + e, e = exp(−|x|) (module docstring)."""
    clipped = emit("ne.minimum", [emit("ne.maximum", [x, const(-CLIP)], {}), const(CLIP)], {})
    e = emit("ne.exp", [emit("ne.minimum", [clipped, emit("ne.mul", [clipped, const(-1.0)], {})], {})], {})
    ramp = emit("ne.minimum", [emit("ne.maximum", [emit("ne.mul", [clipped, const(RAMP)], {}), const(0.0)], {}),
                               const(1.0)], {})
    step = emit("ne.minimum", [emit("ne.mul", [ramp, const(RAMP)], {}), const(1.0)], {})
    return emit("ne.maximum", [e, step], {}), emit("ne.add", [e, const(1.0)], {})


def sigmoid(emit, const, x):
    numerator, denominator = _logistic(emit, const, x)
    return emit("ne.real_div", [numerator, denominator], {})


def silu(emit, const, x):
    numerator, denominator = _logistic(emit, const, x)
    return emit("ne.real_div", [emit("ne.mul", [x, numerator], {}), denominator], {})


def softplus(emit, const, x):
    negated = emit("ne.mul", [x, const(-1.0)], {})
    magnitude = emit("ne.maximum", [x, negated], {})
    u = emit("ne.exp", [emit("ne.mul", [magnitude, const(-1.0)], {})], {})
    s = emit("ne.real_div", [u, emit("ne.add", [u, const(2.0)], {})], {})
    s2 = emit("ne.mul", [s, s], {})
    poly = const(SERIES[-1])
    for c in reversed(SERIES[:-1]):                         # Horner: 1/3 + s²(1/5 + s²(… + s²/13))
        poly = emit("ne.add", [const(c), emit("ne.mul", [s2, poly], {})], {})
    series = emit("ne.add", [const(1.0), emit("ne.mul", [s2, poly], {})], {})
    log1p = emit("ne.mul", [emit("ne.mul", [s, series], {}), const(2.0)], {})
    return emit("ne.add", [emit("ne.maximum", [x, const(0.0)], {}), log1p], {})
