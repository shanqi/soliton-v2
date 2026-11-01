"""Authoring overrides and the composite marker of the qwen3_5 family (03-model-packages.md), each installed in
mlx-lm's qwen3_5 module namespace only and each with its parity test (tests/)."""
import mlx.core as mx
from mlx_lm.models import qwen3_5

from soliton.authoring import Override, namespace_with
from soliton.trace.markers import CompositeMarker

TESTS = "compiler/soliton/models/qwen3_5/tests"


def _pure_ops(stock):
    """mlx-lm's own pure-ops recurrence, also where its Metal kernel would run (EXP-0011)."""
    def gated_delta_update(*args, **kwargs):
        return stock(*args, **{**kwargs, "use_kernel": False})
    return gated_delta_update


def _no_contiguous(stock):
    """mlx.core for the qwen3_5 module, with `contiguous` as the identity: it only changes memory layout."""
    return namespace_with(stock, contiguous=lambda x, *args, **kwargs: x)


OVERRIDES = [
    Override("pure-ops-recurrence", "the GPU kernel path traces as kernel source that no back end can lower",
             qwen3_5, "gated_delta_update", _pure_ops, f"{TESTS}/test_overrides.py::test_pure_ops_recurrence"),
    Override("no-contiguous", "the exporter cannot serialize the contiguous primitive; the call only changes memory "
             "layout", qwen3_5, "mx", _no_contiguous, f"{TESTS}/test_overrides.py::test_no_contiguous"),
]


def _gated_delta_types(q, k, v, a, b, a_log, dt_bias, state, mask=None):
    """y like v in q's dtype; the next state in float32, since the gates are computed in float32."""
    return [(v.shape, q.dtype), (state.shape, mx.float32)]


def _gated_delta_call(args, kwargs):
    if kwargs.get("lower_bound") is not None or kwargs.get("allow_neg_eigval"):
        return "lower_bound and allow_neg_eigval change the gates the composite stands for"
    return None


MARKERS = [
    CompositeMarker("soliton.gated_delta", 1, "mlx_lm.models.gated_delta.gated_delta_update", qwen3_5,
                    "gated_delta_update", inputs=("q", "k", "v", "a", "b", "A_log", "dt_bias", "state", "mask"),
                    required=8, outputs=("y", "state_out"), output_types=_gated_delta_types,
                    parity_test=f"{TESTS}/test_markers.py::test_gated_delta", attrs={"state_layout": "B,Hv,Dv,Dk"},
                    check_call=_gated_delta_call),
]
