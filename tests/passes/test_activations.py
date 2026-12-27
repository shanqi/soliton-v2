"""The composed activations (M0's forms, EXP-0012): accurate in fp32 across the range a gate or decay meets, with no
overflow where log(1 + exp(x)) would overflow, and every constant fp16-safe."""
import numpy as np
from equivalence import Builder

from soliton import interp
from soliton.ir.verify import unsafe_constant
from soliton.lower import activations

X = np.concatenate([np.linspace(-100, 100, 2001), [-11.0, -10.99, 11.09, 88.8, 95.0]]).astype(np.float32)


def run(form, *coefficients):
    b = Builder()
    x = b.value((X.size,))

    def emit(kind, operands, attrs):
        return b.op(kind, *operands, **attrs)

    def const(c):
        return b.value((), const={"inline": float(c)})
    module = b.module([x], [getattr(activations, form)(emit, const, x, *coefficients)])
    assert not [v.id for v in b.values if v.const and unsafe_constant(v)]
    f = module.function("f")
    return interp.run(module, "f", {f.args[0].value: X})[f.results[0].value]


def test_sigmoid_is_exact_down_to_minus_11_and_floored_below():
    exact = 1 / (1 + np.exp(-X.astype(np.float64)))
    got = run("sigmoid")
    above = X >= -11
    np.testing.assert_allclose(got[above], exact[above], rtol=1e-6, atol=1e-7)
    assert np.all(np.abs(got[~above] - exact[~above]) < 1.7e-5)


def test_softplus_is_accurate_and_finite_everywhere():
    exact = np.logaddexp(0, X.astype(np.float64))
    got = run("softplus")
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, exact, rtol=1e-6, atol=1e-7)
    a = 9e-4                                    # a slow decay at a large input stays a decay, not 0
    assert abs(np.exp(-a * got[X == 95.0][0]) - np.exp(-a * 95.0)) < 1e-6


def test_silu_matches_above_the_floor():
    exact = X / (1 + np.exp(-X.astype(np.float64)))
    got = run("silu")
    above = X >= -11
    np.testing.assert_allclose(got[above], exact[above], rtol=1e-6, atol=1e-6)


def test_gelu_approx_matches_above_the_floor_and_stays_near_zero_below():
    a, b = (2 / np.pi) ** 0.5, 0.044715
    x = X.astype(np.float64)
    exact = 0.5 * x * (1 + np.tanh(a * (x + b * x ** 3)))
    got = run("gelu_approx", a, b)
    floor = activations.gelu_floor(a, b)
    assert abs(2 * a * (floor + b * floor ** 3) - activations.SIGMOID_FLOOR) < 1e-6 and -4.1 < floor < -4.0
    above = X >= floor
    np.testing.assert_allclose(got[above], exact[above], rtol=1e-6, atol=1e-6)
    assert np.all(np.abs(got[~above] - exact[~above]) < 7e-5)
