"""kv-pattern: where a stateful KV-cache update runs (EXP-0003).

A: a runtime-indexed slice_update on a state, with int32 index arithmetic (toy size). B: a one-hot blend
on a state. C: the cache as a plain input and the new key as an output ("readonly I/O"). The compute plan
gives each op's device. Latency of B and C is kept for information: EXP-0003 timed them from Python, and
the comparison that decides the KV pattern per bucket is EXP-0018.
"""
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from . import base, coreml

NAME, EXPERIMENTS = "kv-pattern", ["EXP-0003"]
RECORDED = {"A dynamic slice_update on a state": "cpu", "B one-hot blend on a state": "ne",
            "C cache as input, new key as output": "ne"}
RECORDED_US = {"B one-hot blend on a state": 500.0, "C cache as input, new key as output": 734.0}


def dynamic_update(rng, channels=256, positions=512):
    w = (rng.standard_normal((channels, channels, 1, 1)) * 0.02).astype(np.float16)

    @mb.program(input_specs=[mb.TensorSpec((1, channels, 1, 1), dtype=types.fp16),
                             mb.TensorSpec((1,), dtype=types.int32),
                             mb.StateTensorSpec((1, channels, 1, positions), dtype=types.fp16)],
                opset_version=coreml.OPSET)
    def prog(x, pos, cache):
        k = mb.conv(x=x, weight=w)
        old = mb.read_state(input=cache)
        zero = np.array([0], dtype=np.int32)
        begin = mb.concat(values=[zero, zero, zero, pos], axis=0)
        end = mb.concat(values=[np.array([1, channels, 1], dtype=np.int32), mb.add(x=pos, y=np.int32(1))], axis=0)
        new = mb.slice_update(x=old, update=k, begin=begin, end=end)
        mb.coreml_update_state(state=cache, value=new)
        return mb.reduce_sum(x=mb.mul(x=new, y=new), axes=[3], keep_dims=True)

    feed = {"x": rng.standard_normal((1, channels, 1, 1)).astype(np.float16), "pos": np.array([3], dtype=np.int32)}
    return prog, feed, True


def blend(rng, stateful, channels=1024, positions=1024):
    wk, wq, wo = ((rng.standard_normal((channels, channels, 1, 1)) * 0.02).astype(np.float16) for _ in range(3))
    cache_spec = mb.StateTensorSpec if stateful else mb.TensorSpec

    @mb.program(input_specs=[mb.TensorSpec((1, channels, 1, 1), dtype=types.fp16),
                             mb.TensorSpec((1, 1, 1, positions), dtype=types.fp16),
                             mb.TensorSpec((1, 1, 1, positions), dtype=types.fp16),
                             cache_spec((1, channels, 1, positions), dtype=types.fp16)], opset_version=coreml.OPSET)
    def prog(x, wmask, amask, cache):
        k, q = mb.conv(x=x, weight=wk), mb.conv(x=x, weight=wq)
        old = mb.read_state(input=cache) if stateful else cache
        new = mb.add(x=mb.mul(x=old, y=mb.sub(x=np.float16(1.0), y=wmask)), y=mb.mul(x=k, y=wmask))
        if stateful:
            mb.coreml_update_state(state=cache, value=new)
        scores = mb.reduce_sum(x=mb.mul(x=q, y=new), axes=[1], keep_dims=True)
        p = mb.softmax(x=mb.add(x=mb.mul(x=scores, y=np.float16(1 / 32)), y=amask), axis=3)
        y = mb.conv(x=mb.reduce_sum(x=mb.mul(x=new, y=p), axes=[3], keep_dims=True), weight=wo)
        return y if stateful else (y, k)

    wmask = np.zeros((1, 1, 1, positions), np.float16)
    wmask[..., 3] = 1.0
    feed = {"x": rng.standard_normal((1, channels, 1, 1)).astype(np.float16), "wmask": wmask,
            "amask": np.zeros((1, 1, 1, positions), np.float16)}
    if not stateful:
        feed["cache"] = np.zeros((1, channels, 1, positions), np.float16)
    return prog, feed, stateful


def run(rounds, fingerprint, log=print):
    rng = np.random.default_rng(0)
    builders = {"A dynamic slice_update on a state": lambda: dynamic_update(rng),
                "B one-hot blend on a state": lambda: blend(rng, True),
                "C cache as input, new key as output": lambda: blend(rng, False)}
    samples, checks = {}, []
    for name, build in builders.items():
        prog, feed, stateful = build()
        model = coreml.convert(prog)
        rows = coreml.planned_devices(model)
        sample = {"placement": coreml.placement(rows), "ops": rows}
        if name in RECORDED_US:
            sample["p50_us"] = coreml.latency_us(model, feed, rounds, state=model.make_state() if stateful else None)
        samples[name] = sample
        log(f"  {name}: {sample['placement']}")
        checks.append(base.exact(f"{name}: placement", RECORDED[name], sample["placement"]))
        if name in RECORDED_US:
            checks.append(base.info(f"{name}: p50 (us)", RECORDED_US[name], round(float(np.mean(sample["p50_us"])), 1),
                                    "EXP-0003 timed this from Python; information only"))
    return base.ProbeResult(NAME, EXPERIMENTS, {}, samples, checks)
