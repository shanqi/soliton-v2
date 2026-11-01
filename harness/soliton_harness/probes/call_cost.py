"""call-cost: placement threshold, fixed cost per Neural Engine call and weight-streaming rate (EXP-0007).

Chains of L fp16 1x1 convs (C x C) on a (1, C, 1, 1) input, converted for CPU_AND_NE. The sweep shows
where Core ML starts placing such chains on the Neural Engine. Over the Neural Engine-placed chains, a
linear fit of latency against weight megabytes gives the fixed cost per call (the intercept) and the
streaming rate (the slope), one fit per timing round.
"""
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from . import base, coreml

NAME, EXPERIMENTS = "call-cost", ["EXP-0007"]
# EXP-0007's recorded results: placement of single chains at S = 1, the fit and the core count.
RECORDED_PLACEMENT = {(512, 1): "cpu", (1024, 1): "cpu", (2048, 1): "cpu", (2048, 2): "cpu", (3072, 1): "ne",
                      (2048, 4): "ne"}
FIT = [(2048, n) for n in (4, 6, 8, 12, 16, 24)] + [(3072, n) for n in (1, 2, 3, 4)]
RECORDED_FIXED_US, RECORDED_US_PER_MB, RECORDED_NE_CORES = 182.0, 13.6, 16


def chain(channels, layers, rng):
    weights = [(rng.standard_normal((channels, channels, 1, 1)) * 0.02).astype(np.float16) for _ in range(layers)]

    @mb.program(input_specs=[mb.TensorSpec((1, channels, 1, 1), dtype=types.fp16)], opset_version=coreml.OPSET)
    def program(x):
        for w in weights:
            x = mb.conv(x=x, weight=w)
        return x

    return program


def run(rounds, fingerprint, log=print):
    rng = np.random.default_rng(0)
    samples = {}
    for channels, layers in sorted(set(RECORDED_PLACEMENT) | set(FIT)):
        key = f"C={channels} L={layers}"
        model = coreml.convert(chain(channels, layers, rng))
        rows = coreml.planned_devices(model)
        feed = {"x": rng.standard_normal((1, channels, 1, 1)).astype(np.float16)}
        samples[key] = {"channels": channels, "layers": layers, "weight_mb": channels * channels * 2 * layers / 1e6,
                        "placement": coreml.placement(rows), "p50_us": coreml.latency_us(model, feed, rounds)}
        log(f"  {key}: {samples[key]['placement']}, p50 {np.mean(samples[key]['p50_us']):.0f} us")

    points = [samples[f"C={c} L={n}"] for c, n in FIT if samples[f"C={c} L={n}"]["placement"] == "ne"]
    fits = [np.polyfit([p["weight_mb"] for p in points], [p["p50_us"][r] for p in points], 1) for r in range(rounds)]
    slopes, intercepts = [float(f[0]) for f in fits], [float(f[1]) for f in fits]
    on_ne = [samples[f"C={c} L={n}"]["weight_mb"] for c, n in RECORDED_PLACEMENT
             if samples[f"C={c} L={n}"]["placement"] == "ne"]
    checks = [base.exact(f"placement C={c} L={n} ({c * c * 2 * n / 1e6:.1f} MB)", recorded,
                         samples[f"C={c} L={n}"]["placement"])
              for (c, n), recorded in sorted(RECORDED_PLACEMENT.items())]
    checks += [base.exact("Neural Engine cores", RECORDED_NE_CORES, fingerprint["ne_cores"]),
               base.timing("fixed cost per call (us)", RECORDED_FIXED_US, intercepts),
               base.timing("streaming cost (us per MB of fp16 weights)", RECORDED_US_PER_MB, slopes)]
    profile = {"call_fixed_us": round(float(np.mean(intercepts)), 1),
               "bandwidth_gbps": round(1e3 / float(np.mean(slopes)), 1),
               "ne_min_weight_mb": round(min(on_ne), 1) if on_ne else None}
    samples["fit"] = {"points": len(points), "slopes_us_per_mb": slopes, "intercepts_us": intercepts}
    return base.ProbeResult(NAME, EXPERIMENTS, profile, samples, checks)
