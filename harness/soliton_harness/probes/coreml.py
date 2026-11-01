"""Core ML helpers for the probes: convert MIL programs, read compute plans, time predictions.

`planned_devices` and `planned_residency` are the compute-plan residency helper: the preferred device of
every op, and the share of the program's estimated cost that each device would take.
"""
import collections
import importlib.metadata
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


def planned_devices(model, units="cpu_and_ne"):
    """For each op of the main function: its name, preferred and supported devices, and estimated cost."""
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=UNITS[units])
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
