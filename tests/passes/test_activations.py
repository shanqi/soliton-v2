"""The composed activations (M0's forms, EXP-0012; the sigmoid's EXP-0065's V1b): accurate in fp32 across the whole
range, both tails included, with no overflow where exp(-x) or log(1 + exp(x)) would overflow, and every constant
fp16-safe; finite in fp16 under the declared rounding; and Core ML's CPU, fp32 and fp16, computing them as the
interpreter does. Nothing runs on the Neural Engine here."""
import numpy as np
import pytest
from equivalence import Builder

from soliton import interp, ir
from soliton.backends import coreml
from soliton.ir.verify import unsafe_constant
from soliton.lower import activations

EDGES = [-60.0, -40.0, -20.0, -12.0, -11.0, -10.99, 0.0, 1e-7, 5e-7, 2.0 ** -20, 2.0 ** -10, 1e-3, 11.09, 60.0, 88.8,
         95.0]
X = np.concatenate([np.linspace(-100, 100, 2001), EDGES]).astype(np.float32)
FP16_ULP = 2.0 ** -11               # fp16's relative spacing
FP16_NORMAL = 2.0 ** -14            # fp16's smallest normal; the declared rounding flushes below it


def run(form, x=X, dtype="fp32"):
    b = Builder()
    v = b.value((x.size,), dtype)

    def emit(kind, operands, attrs):
        return b.op(kind, *operands, **attrs)

    def const(c):
        return b.value((), dtype, const={"inline": float(c)})
    module = b.module([v], [getattr(activations, form)(emit, const, v)])
    assert not [w.id for w in b.values if w.const and unsafe_constant(w)]
    f = module.function("f")
    rounding = "declared" if dtype == "fp16" else None
    return interp.run(module, "f", {f.args[0].value: x}, rounding=rounding)[f.results[0].value]


def exact(form, x):
    x = np.asarray(x, np.float64)
    s = 1 / (1 + np.exp(-x))
    return s if form == "sigmoid" else x * s


@pytest.mark.parametrize("form", ["sigmoid", "silu"])
def test_sigmoid_and_silu_are_exact_over_the_whole_range(form):
    """Within 2e-6 of float64 everywhere, the tails included; beyond the clip at ±60, sigmoid within exp(-60) and
    silu within |x| exp(-60), under 1e-23 here."""
    np.testing.assert_allclose(run(form), exact(form, X), rtol=2e-6, atol=1e-23)


@pytest.mark.parametrize("form", ["sigmoid", "silu"])
def test_below_minus_11_the_tails_follow_exp(form):
    """Regression (EXP-0065): the lowering clamped the sigmoid's input at -11, holding sigmoid(-11) ≈ 1.7e-5 below
    it, so silu(-20) came out -3.3e-4 for -4.1e-8."""
    x = np.array([-12.0, -20.0, -40.0], np.float32)
    np.testing.assert_allclose(run(form, x), exact(form, x), rtol=1e-5)


def test_softplus_is_accurate_and_finite_everywhere():
    want = np.logaddexp(0, X.astype(np.float64))
    got = run("softplus")
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    a = 9e-4                                    # a slow decay at a large input stays a decay, not 0
    assert abs(np.exp(-a * got[X == 95.0][0]) - np.exp(-a * 95.0)) < 1e-6


def fp16_budget(form, x, want):
    """A few fp16 roundings of the value, and what the flush below fp16's smallest normal loses (|x| times it in
    silu)."""
    flushed = FP16_NORMAL * (np.maximum(np.abs(np.asarray(x, np.float64)), 1.0) if form == "silu" else 1.0)
    return 4 * FP16_ULP * np.abs(want) + flushed


@pytest.mark.parametrize("form", ["sigmoid", "silu"])
def test_in_fp16_the_forms_stay_finite_and_within_a_few_roundings(form):
    """The declared rounding (fp16, subnormals flushed): no overflow anywhere in fp16's range of interest."""
    x = X.astype(np.float16).astype(np.float32)
    got, want = np.asarray(run(form, x, "fp16"), np.float64), exact(form, x)
    assert np.isfinite(got).all()
    assert (np.abs(got - want) <= fp16_budget(form, x, want)).all()


def lowered(form, n, dtype):
    """A lowered module of one function, y = form(x) over (1, 1, 1, n), every value in `dtype`."""
    values, ops = [ir.Value("x", (1, 1, 1, n), dtype, "bc1s")], []

    def emit(kind, operands, attrs):
        r = ir.Value(f"v{len(values)}", (1, 1, 1, n), dtype, "bc1s")
        values.append(r)
        ops.append(ir.Op(f"op{len(ops)}", kind, list(operands), [r.id], attrs))
        return r.id

    def const(c):
        values.append(ir.Value(f"c{len(values)}", (), dtype, const={"inline": float(c)}))
        return values[-1].id
    y = getattr(activations, form)(emit, const, "x")
    f = ir.Function("f", "block", [ir.Port("x", "hidden")], [ir.Port(y, "hidden_out")], [], values, ops)
    return ir.Module("lowered", {}, [f], [])


@pytest.mark.parametrize("form", ["sigmoid", "silu"])
def test_core_ml_runs_the_forms_on_the_cpu_as_the_interpreter_does(form):
    """fp32 within 1e-5 of the interpreter's fp32; the fp16 build within the fp16 budget of the interpreter's declared
    rounding (Core ML's CPU may keep the subnormals the declared rounding flushes)."""
    x = X.reshape(1, 1, 1, -1)
    module = lowered(form, X.size, "fp32")
    want = interp.run(module, "f", {"x": x})[module.function("f").results[0].value]
    got = coreml.convert(coreml.emit(module, "f", {}, precision="fp32", states="io"), "fp32").predict({"hidden": x})
    np.testing.assert_allclose(got["hidden_out"].reshape(x.shape), want, rtol=1e-5, atol=1e-23)
    x16 = x.astype(np.float16)
    module = lowered(form, X.size, "fp16")
    assert ir.verify(module) == []
    want = interp.run(module, "f", {"x": x16.astype(np.float32)}, rounding="declared")[
        module.function("f").results[0].value]
    got = np.asarray(coreml.convert(coreml.emit(module, "f", {}), "fp16").predict({"hidden": x16})["hidden_out"],
                     np.float64).reshape(x.shape)
    assert np.isfinite(got).all()
    assert (np.abs(got - want) <= fp16_budget(form, x16, np.asarray(want, np.float64))).all()
