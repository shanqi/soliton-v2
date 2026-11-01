"""Parity of the qwen3_5 composite marker (03-model-packages.md): outside capture the marked call is the stock
function; during capture each DeltaNet layer records one marker with the stock outputs' types and the attribute
payload, however its inputs are passed; and the stock function is the composite the IR's soliton.gated_delta stands
for, with the type the IR gives it."""
import inspect
import json

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import gated_delta, qwen3_5

from soliton import interp, ir
from soliton.authoring import installed
from soliton.models.qwen3_5 import FAMILY
from soliton.models.qwen3_5.overrides import MARKERS, OVERRIDES
from soliton.trace.markers import MarkerError, capture

from .configs import tiny
from .test_overrides import PROMPT, generate, model

(MARKER,) = MARKERS
DTYPES = {mx.float32: "fp32", mx.float16: "fp16", mx.bfloat16: "bf16"}
STOCK = [("q", None), ("k", None), ("v", None), ("a", None), ("b", None), ("A_log", None), ("dt_bias", None),
         ("state", None), ("mask", None), ("use_kernel", True), ("lower_bound", None), ("allow_neg_eigval", False)]
rng = np.random.default_rng(0)


def inputs(S, masked, dtype=mx.float32, state=mx.float32):
    shapes = [(1, S, 2, 32), (1, S, 2, 32), (1, S, 6, 32), (1, S, 6), (1, S, 6), (6,), (6,)]
    arrays = [mx.array((rng.standard_normal(s) * 0.3).astype(np.float32)).astype(dtype) for s in shapes]
    arrays[5] = arrays[5].astype(mx.float32)                    # A_log stays float32 (mlx-lm's cast predicate)
    arrays.append(mx.array((rng.standard_normal((1, 6, 32, 32)) * 0.3).astype(np.float32)).astype(state))
    return arrays + ([mx.array(rng.random((1, S)) > 0.3)] if masked else [])


def markers(events):
    return [e for e in events if e.get("type") == "primitive" and e["name"] == "CustomKernel"]


def payloads(kernel_events):
    found = []
    for e in kernel_events:
        source = next(str(a) for a in e["arguments"] if "composite marker" in str(a))
        found.append(json.loads(source.split("// ", 1)[1].splitlines()[0]))
    return found


def test_the_stock_signature_is_the_one_the_marker_binds():
    """An mlx-lm upgrade that changes gated_delta_update's parameters fails here, not in a capture."""
    signature = inspect.signature(gated_delta.gated_delta_update)
    assert [(p.name, None if p.default is inspect.Parameter.empty else p.default)
            for p in signature.parameters.values()] == STOCK
    assert MARKER.stock_signature() == signature


@pytest.mark.parametrize("S, masked", [(1, False), (5, True)])
def test_gated_delta(S, masked):
    args = inputs(S, masked)
    with mx.stream(mx.cpu):
        y, state = gated_delta.gated_delta_update(*args[:8], args[8] if masked else None, use_kernel=False)
        with installed(*OVERRIDES, MARKER.override()):
            y2, state2 = qwen3_5.gated_delta_update(*args[:8], args[8] if masked else None, use_kernel=True)
    np.testing.assert_array_equal(np.array(y), np.array(y2))                # outside capture: the stock function
    np.testing.assert_array_equal(np.array(state), np.array(state2))
    assert [(tuple(o.shape), o.dtype) for o in (y, state)] == [(tuple(s), d) for s, d in MARKER.output_types(*args)]
    expected = interp.OPS["soliton.gated_delta"]([np.array(a) for a in args], {})
    for got, e in zip((y, state), expected, strict=True):                   # the composite's meaning in the IR
        np.testing.assert_allclose(np.array(got), e, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype, state", [(mx.float32, mx.float32), (mx.bfloat16, mx.float32), (mx.float16, mx.float16),
                                          (mx.bfloat16, mx.float16)])
def test_the_marker_the_stock_function_and_the_ir_agree_on_types(dtype, state):
    args = inputs(5, True, dtype, state)
    with mx.stream(mx.cpu):
        stock = gated_delta.gated_delta_update(*args, use_kernel=False)
    declared = [(tuple(s), DTYPES[d]) for s, d in MARKER.output_types(*args)]
    assert [(tuple(o.shape), DTYPES[o.dtype]) for o in stock] == declared

    class Spec:
        def __init__(self, a):
            self.shape, self.dtype = tuple(a.shape), DTYPES.get(a.dtype, "bool")
    assert ir.infer("soliton.gated_delta", [Spec(a) for a in args], {}) == declared


def test_a_capture_records_one_marker_per_deltanet_layer():
    m = model()
    with FAMILY.patched():
        unmarked = np.array(generate(m))
        cache = m.make_cache()
        mx.eval(m(mx.array(PROMPT), cache=cache))
        events = []
        with capture():
            mx.export_function(events.append, lambda t: m(t, cache=cache), mx.array([[5]]))
    found = markers(events)
    assert len(found) == sum(layer.is_linear for layer in m.language_model.model.layers) == 3
    assert all(MARKER.kernel_name in str(e["arguments"][0]) for e in found)
    assert payloads(found) == [{"composite": "soliton.gated_delta", "version": 1, "state_layout": "B,Hv,Dv,Dk",
                                "inputs": list(MARKER.inputs[:8])}] * 3
    assert qwen3_5.gated_delta_update is gated_delta.gated_delta_update and qwen3_5.mx is mx    # restored by identity
    with installed(*OVERRIDES):                                     # the marker passed calls through unchanged
        np.testing.assert_array_equal(np.array(generate(m)), unmarked)


def test_a_masked_prefill_marks_the_mask_too():
    m = model()
    cache = m.make_cache()
    for c in cache:
        if not hasattr(c, "keys"):                     # zero states as inputs, as the tracer's state shims give them
            c[0], c[1] = mx.zeros((1, 3, 2 * 2 * 32 + 6 * 32)), mx.zeros((1, 6, 32, 32))
            c.prepare(lengths=[6])
    events = []
    with FAMILY.patched(), capture():
        mx.export_function(events.append, lambda t: m(t, cache=cache), mx.array(PROMPT))
    assert {p["inputs"][-1] for p in payloads(markers(events))} == {"mask"}


def test_inputs_passed_by_keyword_are_marked():
    args = inputs(3, True)
    events = []
    with installed(*OVERRIDES, MARKER.override()), capture():
        mx.export_function(events.append, lambda *a: qwen3_5.gated_delta_update(*a[:7], state=a[7], mask=a[8]), *args)
    (payload,) = payloads(markers(events))
    assert payload["inputs"] == list(MARKER.inputs)


def test_calls_outside_the_composite_are_refused_during_capture():
    args = inputs(1, False)
    with installed(*OVERRIDES, MARKER.override()), capture():
        with pytest.raises(MarkerError, match="inputs state must be arrays"):
            qwen3_5.gated_delta_update(*args[:7], None)
        with pytest.raises(MarkerError, match="lower_bound=-5.0 changes what the composite computes"):
            qwen3_5.gated_delta_update(*args, lower_bound=-5.0)
        with pytest.raises(MarkerError, match="allow_neg_eigval=True"):
            qwen3_5.gated_delta_update(*args, allow_neg_eigval=True)
        with pytest.raises(MarkerError, match="unexpected keyword"):
            qwen3_5.gated_delta_update(*args, chunk=16)
        with pytest.raises(MarkerError, match="lower_bound=array"):
            qwen3_5.gated_delta_update(*args, lower_bound=mx.array(-5.0))
        y, state = qwen3_5.gated_delta_update(*args, use_kernel=False)     # use_kernel changes how only
        assert bool(mx.isnan(y).all()) and bool(mx.isnan(state).all())      # never evaluate a marker: it is NaN


def test_the_config_is_the_tiny_one():
    assert tiny()["text_config"]["linear_num_value_heads"] == 6                # the inputs above use its head counts
