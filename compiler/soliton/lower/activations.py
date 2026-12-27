"""Composed activations for the Neural Engine (07-linear-attention.md, EXP-0012; M0's `sig_acc`, `silu_acc` and
`softplus_acc` in EXP-0017's `sblib.py`). The native sigmoid, SiLU and softplus are inaccurate on the Neural Engine
in their negative tails, and log(1 + exp(x)) overflows fp16 above x ≈ 11, so the lowering passes emit:

- sigmoid(x) = 1 / (1 + exp(−max(x, −11))): exact down to −11, where exp(11) still fits fp16; below, it holds
  sigmoid(−11) ≈ 1.7e-5;
- silu(x) = x · sigmoid(x);
- gelu_approx(x) = x · sigmoid(2a·(x + b·x³)), which x / 2 · (1 + tanh(a·(x + b·x³))) equals, for x held at or above
  the point where the sigmoid's argument reaches −11 (x ≈ −4: the value there, −7e-5, stands for all below it, which
  are nearer 0), and the cubic's own x at or below 8, where the sigmoid is 1 and x³ far from overflow;
- softplus(x) = max(x, 0) + log1p(exp(−|x|)), with log1p(u) = 2·artanh(u / (2 + u)) by its odd series. M0 took four
  terms, which suffice in fp16; seven (to s¹³) keep it within 1e-8 in fp32, so the interpreter checks stay tight.

Every constant is a normal fp16 number. `emit(kind, operands, attrs)` makes one op and returns its result; `const(x)`
a full-precision scalar constant (weak in the ne rules)."""

SIGMOID_FLOOR = -11.0
GELU_ONE = 8.0              # from here on gelu_approx(x) is x
SERIES = (1 / 3, 1 / 5, 1 / 7, 1 / 9, 1 / 11, 1 / 13)


def sigmoid(emit, const, x):
    clamped = emit("ne.maximum", [x, const(SIGMOID_FLOOR)], {})
    e = emit("ne.exp", [emit("ne.mul", [clamped, const(-1.0)], {})], {})
    return emit("ne.real_div", [const(1.0), emit("ne.add", [e, const(1.0)], {})], {})


def silu(emit, const, x):
    return emit("ne.mul", [x, sigmoid(emit, const, x)], {})


def gelu_floor(scale, cubic):
    """The x at which 2a·(x + b·x³) is SIGMOID_FLOOR, by bisection."""
    lo, hi = SIGMOID_FLOOR / (2 * scale), 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 2 * scale * (mid + cubic * mid ** 3) < SIGMOID_FLOOR else (lo, mid)
    return hi


def gelu_approx(emit, const, x, scale, cubic):
    held = emit("ne.maximum", [x, const(gelu_floor(scale, cubic))], {})
    y = emit("ne.minimum", [held, const(GELU_ONE)], {})
    slope = emit("ne.add", [emit("ne.mul", [emit("ne.mul", [y, y], {}), const(-2 * scale * cubic)], {}),
                            const(-2 * scale)], {})
    e = emit("ne.exp", [emit("ne.mul", [y, slope], {})], {})
    return emit("ne.mul", [held, emit("ne.real_div", [const(1.0), emit("ne.add", [e, const(1.0)], {})], {})], {})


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
