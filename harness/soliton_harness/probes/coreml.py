"""Core ML helpers for the probes: convert MIL programs, read compute plans, time predictions.

`planned_devices` and `planned_residency` are the compute-plan residency helper: the preferred device of
every op, and the share of the program's estimated cost that each device would take.
"""
import collections
import importlib.metadata
import pathlib
import time
import warnings

import coremltools as ct
import numpy as np
from coremltools.models import compute_device
from coremltools.models.compute_plan import MLComputePlan

OPSET = ct.target.iOS18
UNITS = {"cpu_and_ne": ct.ComputeUnit.CPU_AND_NE, "cpu_only": ct.ComputeUnit.CPU_ONLY,
         "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU}
RESIDENCY_KEYS = {"ne": "neural_engine", "gpu": "gpu", "cpu": "cpu"}


def version():
    return importlib.metadata.version("coremltools")


def convert(program, units="cpu_and_ne"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ct.convert(program, convert_to="mlprogram", minimum_deployment_target=OPSET, compute_units=UNITS[units])


def device_name(device):
    if isinstance(device, compute_device.MLNeuralEngineComputeDevice):
        return "ne"
    if isinstance(device, compute_device.MLGPUComputeDevice):
        return "gpu"
    if isinstance(device, compute_device.MLCPUComputeDevice):
        return "cpu"
    return "unknown"


def compile_model(package, destination):
    """Compile a model package to a .mlmodelc at `destination`."""
    return pathlib.Path(ct.models.utils.compile_model(str(package), str(destination)))


def planned_devices(model, units="cpu_and_ne"):
    """For each op of the main function: its name, preferred and supported devices, and estimated cost."""
    return planned_devices_at(model.get_compiled_model_path(), units)


def planned_devices_at(compiled, units="cpu_and_ne"):
    """planned_devices for a compiled model (.mlmodelc) on disk."""
    plan = MLComputePlan.load_from_path(str(compiled), compute_units=UNITS[units])
    rows = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        rows.append({"op": op.operator_name.split(".")[-1], "preferred": device_name(usage.preferred_compute_device),
                     "supported": sorted({device_name(d) for d in usage.supported_compute_devices}),
                     "cost": None if cost is None else float(cost.weight)})
    return rows


def placement(rows, ops=None):
    """'ne', 'gpu' or 'cpu' when every op (or every op named in `ops`) prefers that device, else 'mixed'."""
    preferred = {r["preferred"] for r in rows if ops is None or r["op"] in ops}
    return preferred.pop() if len(preferred) == 1 else ("mixed" if preferred else "none")


def planned_residency(rows):
    """Share of the estimated cost per preferred device; op counts stand in where costs are missing."""
    use_cost = all(r["cost"] is not None for r in rows)
    totals = collections.Counter()
    for r in rows:
        totals[r["preferred"]] += r["cost"] if use_cost else 1.0
    total = sum(totals.values())
    return {RESIDENCY_KEYS[d]: v / total for d, v in sorted(totals.items()) if d in RESIDENCY_KEYS} if total else {}


def placement_probe(directory):
    """EXP-0013's probe model, saved as directory/probe.mlpackage: 12 fp16 1x1 convs (768 channels) with ReLU
    on a (1, 768, 1, 64) input, which the compute plan places entirely on the Neural Engine."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    channels, tokens, layers = 768, 64, 12
    rng = np.random.default_rng(0)
    weights = [(rng.standard_normal((channels, channels, 1, 1)) / np.sqrt(channels)).astype(np.float16)
               for _ in range(layers)]

    @mb.program(input_specs=[mb.TensorSpec((1, channels, 1, tokens), dtype=types.fp16)], opset_version=OPSET)
    def program(x):
        for w in weights:
            x = mb.relu(x=mb.conv(x=x, weight=w))
        return x

    path = pathlib.Path(directory) / "probe.mlpackage"
    convert(program).save(str(path))
    return path


def predict(model, feed, state=None):
    return model.predict(feed, state=state) if state is not None else model.predict(feed)


def latency_us(model, feed, rounds, warmup_s=1.0, reps=200, state=None):
    """Core ML-reported latency: per round, the p50 of `reps` timed predictions after untimed ones that run
    for at least `warmup_s` seconds and 30 calls (30 calls alone left the first round measurably slower)."""
    p50s = []
    for _ in range(rounds):
        start, calls = time.perf_counter(), 0
        while calls < 30 or time.perf_counter() - start < warmup_s:
            predict(model, feed, state)
            calls += 1
        times = []
        for _ in range(reps):
            predict(model, feed, state)
            times.append(model.last_predict_duration_in_nano_seconds / 1e3)
        p50s.append(float(np.percentile(times, 50)))
    return p50s
