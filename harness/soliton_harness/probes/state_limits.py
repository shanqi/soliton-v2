"""state-limits: the largest state or input tensor Core ML runs correctly, by layout (EXP-0004).

Graph: read the cache (a state, or a plain input) -> one-hot blend of a new column -> write the state back
-> reduce_sum over channels. The cache is fp16, shaped (1, C, 1, T) ("C1T") or (1, C, T, 1) ("CT1").
Each case runs two predictions that write columns 3 and then 5 of a zero cache and checks the outputs, so
a state that is not kept, or a prediction that fails, counts against the case. The outcome is the device
the compute plan prefers for every op, or `failed` / `wrong_result`.

EXP-0004 judged a case by whether the model loaded and had a compute plan; this probe also requires
correct predictions.
"""
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from . import base, coreml

NAME, EXPERIMENTS = "state-limits", ["EXP-0004"]
# (C, T, cache is a state, compute units, layout) -> EXP-0004's recorded outcome
RECORDED = {
    (1024, 2048, True, "cpu_and_ne", "C1T"): "ne",
    (512, 4096, True, "cpu_and_ne", "C1T"): "ne",
    (256, 8192, True, "cpu_and_ne", "C1T"): "ne",
    (128, 16384, True, "cpu_and_ne", "C1T"): "ne",
    (1024, 4096, True, "cpu_and_ne", "C1T"): "failed",
    (1024, 4096, True, "cpu_and_ne", "CT1"): "ne",
    (1024, 4096, False, "cpu_and_ne", "C1T"): "ne",
    (1024, 4096, True, "cpu_only", "C1T"): "cpu",
    (1024, 4096, True, "cpu_and_gpu", "C1T"): "gpu",
}
# Not in EXP-0004: larger C1T states and inputs (a KV cache at T = 8192 is 16 MiB per tensor) and CT1 at 4 MiB.
EXTENDED = [(1024, 8192, True, "cpu_and_ne", "C1T"), (2048, 8192, True, "cpu_and_ne", "C1T"),
            (1024, 2048, True, "cpu_and_ne", "CT1"), (1024, 8192, False, "cpu_and_ne", "C1T"),
            (2048, 8192, False, "cpu_and_ne", "C1T"), (1024, 4096, False, "cpu_and_ne", "CT1")]


def program(channels, positions, stateful, layout):
    shape = (1, channels, 1, positions) if layout == "C1T" else (1, channels, positions, 1)
    mask = (1, 1, 1, positions) if layout == "C1T" else (1, 1, positions, 1)
    cache_spec = mb.StateTensorSpec if stateful else mb.TensorSpec

    @mb.program(input_specs=[mb.TensorSpec((1, channels, 1, 1), dtype=types.fp16),
                             mb.TensorSpec(mask, dtype=types.fp16), cache_spec(shape, dtype=types.fp16)],
                opset_version=coreml.OPSET)
    def prog(x, wmask, cache):
        old = mb.read_state(input=cache) if stateful else cache
        new = mb.add(x=mb.mul(x=old, y=mb.sub(x=np.float16(1.0), y=wmask)), y=mb.mul(x=x, y=wmask))
        if stateful:
            mb.coreml_update_state(state=cache, value=new)
        return mb.reduce_sum(x=new, axes=[1], keep_dims=True)

    return prog, shape, mask


def outcome(case):
    """(outcome, detail) for one case; failures are outcomes, so the sweep continues."""
    channels, positions, stateful, units, layout = case
    prog, shape, mask = program(channels, positions, stateful, layout)
    try:
        model = coreml.convert(prog, units)
        rows = coreml.planned_devices(model, units)
    except Exception as exc:
        return "failed", " ".join(str(exc).split())[:160]
    outputs = []
    try:
        state = model.make_state() if stateful else None
        for column in (3, 5):
            wmask = np.zeros(mask, np.float16)
            wmask.flat[column] = 1.0
            feed = {"x": np.ones((1, channels, 1, 1), np.float16), "wmask": wmask}
            if not stateful:
                feed["cache"] = np.zeros(shape, np.float16)
            (out,) = coreml.predict(model, feed, state).values()
            outputs.append(np.asarray(out, dtype=np.float32).reshape(-1))
    except Exception as exc:
        return "failed", " ".join(str(exc).split())[:160]
    expected_second = {3, 5} if stateful else {5}  # a state keeps column 3; a plain input starts from zeros again
    for out, columns in zip(outputs, ({3}, expected_second), strict=True):
        want = np.zeros(positions, np.float32)
        want[list(columns)] = channels
        if not np.array_equal(out, want):
            return "wrong_result", f"columns {sorted(np.flatnonzero(out).tolist())[:8]} set, expected {sorted(columns)}"
    return coreml.placement(rows), ""


def mib(case):
    return case[0] * case[1] * 2 / 2**20


def limit(results, stateful, layout):
    """Largest size that ran correctly on the Neural Engine; '>=' that size when no larger one failed."""
    cases = [(mib(c), r) for c, (r, _) in results.items()
             if c[2] == stateful and c[3] == "cpu_and_ne" and c[4] == layout]
    ok = [size for size, r in cases if r == "ne"]
    if not ok:
        return None
    best = round(max(ok), 2)
    return best if any(size > best and r != "ne" for size, r in cases) else f">={best:g}"


def run(rounds, fingerprint, log=print):
    results = {}
    for case in list(RECORDED) + EXTENDED:
        results[case] = outcome(case)
        log(f"  C={case[0]} T={case[1]} {'state' if case[2] else 'input'} {case[3]} {case[4]}: {results[case][0]}")
    label = {c: f"C={c[0]} T={c[1]} {'state' if c[2] else 'input'} {c[3]} {c[4]} ({mib(c):g} MiB)" for c in results}
    checks = [base.exact(label[c], recorded, results[c][0]) for c, recorded in RECORDED.items()]
    checks += [base.info(label[c], None, results[c][0], "not in EXP-0004") for c in EXTENDED]
    profile = {"state_limits": {"C1T_max_mb": limit(results, True, "C1T"), "CT1_max_mb": limit(results, True, "CT1"),
                                "input_max_mb": limit(results, False, "C1T")}}
    samples = {label[c]: {"channels": c[0], "positions": c[1], "state": c[2], "units": c[3], "layout": c[4],
                          "mib": mib(c), "outcome": r, "detail": d} for c, (r, d) in results.items()}
    return base.ProbeResult(NAME, EXPERIMENTS, profile, samples, checks)
