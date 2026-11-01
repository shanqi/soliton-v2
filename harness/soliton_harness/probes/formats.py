"""formats: Neural Engine placement and latency per weight encoding (EXP-0005), with the exact decomposition
of MLX affine int4 (EXP-0006).

A chain of 8 projections of 2048 x 2048 as 1x1 convs, each followed by a multiply by 0.5, on a
(1, 2048, 1, 1) input. A format's placement is the preferred device of its projection ops (of every op for
the exact decomposition, whose reshapes and reductions must stay on the Neural Engine too).
"""
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from . import base, coreml

NAME, EXPERIMENTS = "formats", ["EXP-0005", "EXP-0006"]
D, LAYERS, GROUP = 2048, 8, 64
# format -> (EXP-0005 / EXP-0006 recorded placement, recorded p50 in us)
RECORDED = {
    "fp16": ("ne", 1102.0),
    "int8-per-channel": ("ne", 640.0),
    "int4-per-channel": ("ne", 383.0),
    "int4-block64-input": ("cpu", 859.0),
    "int4-block32-input": ("cpu", 860.0),
    "lut4-per-tensor": ("ne", 401.0),
    "lut4-per-16-outputs": ("ne", 413.0),
    "lut8-per-tensor": ("ne", 621.0),
    "exact-affine-int4": ("ne", 799.0),
}
PROFILE_KEYS = {"int8-per-channel": "int8_pc", "int4-per-channel": "int4_pc", "lut4-per-16-outputs": "lut4_g16",
                "int4-block64-input": "int4_block_in", "lut4-per-tensor": "lut4_tensor",
                "lut8-per-tensor": "lut8_tensor"}


def shift_scale(rng, bits, block):
    q = rng.integers(-(2 ** (bits - 1)), 2 ** (bits - 1), size=(D, D, 1, 1))
    scale = (rng.random((D, D // block, 1, 1)) * 2e-3 + 1e-4).astype(np.float16)
    return mb.constexpr_blockwise_shift_scale(data=q.astype(types.np_int4_dtype if bits == 4 else np.int8), scale=scale)


def lut(rng, bits, group):
    idx = rng.integers(0, 2**bits, size=(D, D, 1, 1)).astype(types.np_uint4_dtype if bits == 4 else np.uint8)
    table = (rng.standard_normal((D // group, 1, 1, 1, 2**bits, 1)) * 0.02).astype(np.float16)
    return mb.constexpr_lut_to_dense(indices=idx, lut=table)


def affine_layer(rng):
    """Random MLX-style affine int4 weights: codes 0..15 with a scale and a bias per row and group of 64 inputs."""
    return (rng.integers(0, 16, size=(D, D)), (rng.random((D, D // GROUP)) * 2e-3 + 1e-4).astype(np.float16),
            (rng.standard_normal((D, D // GROUP)) * 1e-2).astype(np.float16))


def exact_projection(x, codes, scale, bias):
    """EXP-0006: a grouped conv over signed int4 codes with per-output scales, plus a conv over group sums."""
    groups = D // GROUP
    signed = (codes - 8).reshape(D, groups, GROUP).transpose(1, 0, 2).reshape(groups * D, GROUP, 1, 1)
    w = mb.constexpr_blockwise_shift_scale(data=signed.astype(types.np_int4_dtype),
                                           scale=scale.T.reshape(groups * D, 1, 1, 1))
    z = mb.reshape(x=mb.conv(x=x, weight=w, groups=groups), shape=[1, groups, D, 1])
    main = mb.reshape(x=mb.reduce_sum(x=z, axes=[1], keep_dims=False), shape=[1, D, 1, 1])
    sums = mb.reduce_sum(x=mb.reshape(x=x, shape=[1, groups, GROUP, 1]), axes=[2], keep_dims=True)
    folded_bias = (bias.astype(np.float32) + 8.0 * scale.astype(np.float32)).astype(np.float16).reshape(D, groups, 1, 1)
    return mb.add(x=main, y=mb.conv(x=sums, weight=folded_bias))


def program(fmt, rng):
    weights = {
        "fp16": lambda: mb.const(val=(rng.standard_normal((D, D, 1, 1)) * 0.02).astype(np.float16)),
        "int8-per-channel": lambda: shift_scale(rng, 8, D),
        "int4-per-channel": lambda: shift_scale(rng, 4, D),
        "int4-block64-input": lambda: shift_scale(rng, 4, 64),
        "int4-block32-input": lambda: shift_scale(rng, 4, 32),
        "lut4-per-tensor": lambda: lut(rng, 4, D),
        "lut4-per-16-outputs": lambda: lut(rng, 4, 16),
        "lut8-per-tensor": lambda: lut(rng, 8, D),
    }
    layers = [affine_layer(rng) for _ in range(LAYERS)] if fmt == "exact-affine-int4" else None

    @mb.program(input_specs=[mb.TensorSpec((1, D, 1, 1), dtype=types.fp16)], opset_version=coreml.OPSET)
    def prog(x):
        for i in range(LAYERS):
            x = exact_projection(x, *layers[i]) if layers else mb.conv(x=x, weight=weights[fmt]())
            x = mb.mul(x=x, y=np.float16(0.5))
        return x

    return prog


def run(rounds, fingerprint, log=print):
    rng = np.random.default_rng(0)
    samples, checks = {}, []
    for fmt, (recorded_placement, recorded_us) in RECORDED.items():
        model = coreml.convert(program(fmt, rng))
        rows = coreml.planned_devices(model)
        ops = None if fmt == "exact-affine-int4" else {"conv"}
        feed = {"x": rng.standard_normal((1, D, 1, 1)).astype(np.float16)}
        samples[fmt] = {"placement": coreml.placement(rows, ops), "planned_residency": coreml.planned_residency(rows),
                        "p50_us": coreml.latency_us(model, feed, rounds)}
        log(f"  {fmt}: {samples[fmt]['placement']}, p50 {np.mean(samples[fmt]['p50_us']):.0f} us")
        checks.append(base.exact(f"{fmt}: placement", recorded_placement, samples[fmt]["placement"]))
        if recorded_placement == "ne":
            checks.append(base.timing(f"{fmt}: p50 (us)", recorded_us, samples[fmt]["p50_us"]))
        else:
            checks.append(base.info(f"{fmt}: p50 (us)", recorded_us, round(float(np.mean(samples[fmt]["p50_us"])), 1),
                                    "runs on the CPU; information only"))
    formats = {key: samples[fmt]["placement"] == "ne" for fmt, key in PROFILE_KEYS.items()}
    formats["exact_affine_overhead"] = round(float(np.mean(samples["exact-affine-int4"]["p50_us"]))
                                             / float(np.mean(samples["int4-per-channel"]["p50_us"])), 2)
    return base.ProbeResult(NAME, EXPERIMENTS, {"formats": formats}, samples, checks)
