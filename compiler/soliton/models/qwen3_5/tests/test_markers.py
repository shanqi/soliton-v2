"""Parity of the qwen3_5 composite marker (03-model-packages.md): outside capture the marked call is the stock
function; during capture each DeltaNet layer records one marker with the stock outputs' types and the attribute
payload; and the stock function is the composite the IR's soliton.gated_delta stands for."""
import json

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen3_5
from mlx_lm.models.gated_delta import gated_delta_update

from soliton.authoring import installed
from soliton.models.qwen3_5 import FAMILY
from soliton.models.qwen3_5.overrides import MARKERS, OVERRIDES
from soliton.trace.markers import MarkerError, capture

from .configs import tiny
from .test_overrides import PROMPT, generate, model

(MARKER,) = MARKERS
rng = np.random.default_rng(0)


def inputs(S, masked):
    shapes = [(1, S, 2, 32), (1, S, 2, 32), (1, S, 6, 32), (1, S, 6), (1, S, 6), (6,), (6,), (1, 6, 32, 32)]
    arrays = [mx.array((rng.standard_normal(s) * 0.3).astype(np.float32)) for s in shapes]
    return arrays + ([mx.array(rng.random((1, S)) > 0.3)] if masked else [])


def markers(events):
    return [e for e in events if e.get("type") == "primitive" and e["name"] == "CustomKernel"]


def payloads(kernel_events):
    found = []
    for e in kernel_events:
        source = next(str(a) for a in e["arguments"] if "composite marker" in str(a))
        found.append(json.loads(source.split("// ", 1)[1].splitlines()[0]))
    return found


@pytest.mark.parametrize("S, masked", [(1, False), (5, True)])
def test_gated_delta(S, masked):
    args = inputs(S, masked)
    with mx.stream(mx.cpu):
        y, state = gated_delta_update(*args[:8], args[8] if masked else None, use_kernel=False)
        with installed(*OVERRIDES, MARKER.override()):
            y2, state2 = qwen3_5.gated_delta_update(*args[:8], args[8] if masked else None, use_kernel=True)
    np.testing.assert_array_equal(np.array(y), np.array(y2))                # outside capture: the stock function
    np.testing.assert_array_equal(np.array(state), np.array(state2))
    assert [(tuple(o.shape), o.dtype) for o in (y, state)] == [(tuple(s), d) for s, d in MARKER.output_types(*args)]

    from soliton import interp
    expected = interp.OPS["soliton.gated_delta"]([np.array(a) for a in args], {})
    for got, e in zip((y, state), expected, strict=True):                   # the composite's meaning in the IR
        np.testing.assert_allclose(np.array(got), e, rtol=1e-6, atol=1e-6)


def test_a_capture_records_one_marker_per_deltanet_layer():
    m = model()
    with FAMILY.patched():
        stock_free = np.array(generate(m))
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
    with installed(*OVERRIDES):
        np.testing.assert_array_equal(np.array(generate(m)), stock_free)    # the marker is gone after patched()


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


def test_calls_outside_the_composite_are_refused_during_capture():
    args = inputs(1, False)
    with installed(*OVERRIDES, MARKER.override()), capture():
        with pytest.raises(MarkerError, match="must be arrays"):
            qwen3_5.gated_delta_update(*args[:7], None)
        with pytest.raises(MarkerError, match="lower_bound"):
            qwen3_5.gated_delta_update(*args, lower_bound=-5.0)


def test_the_config_is_the_tiny_one():
    assert tiny()["text_config"]["linear_num_value_heads"] == 6                # the inputs above use its head counts
