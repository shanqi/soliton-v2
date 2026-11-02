"""P4's device precision: after P10, the called functions hold only fp16 ne work in one `ne` region and the programs
their host work in a `host` region, so the module meets the Neural Engine rules of the verifier; and the fp16 module,
run with every value rounded to its declared dtype (subnormals flushed), stays within budget of the float32 one."""
import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import PIPELINE, layout, partition, precision
from soliton.lower import weights as P5

# Relative to each result's largest value, declared before measuring: fp16 has 11 significant bits (about 5e-4
# relative), and errors compound through a block's norms, projections and recurrence.
BUDGET = 2e-2


def partitioned(module, mode, shards=1):
    for pid, run in PIPELINE:
        module = P5.run(module, mode) if pid == "P5" else layout.run(module, head_shards=shards) if run is layout.run \
            else run(module)
    return partition.run(module)


def store(traced, entry):
    return traced["store" + entry[entry.index("/"):] if "/" in entry else "store"]


def inputs(f, rng):
    fv = f.value_map()
    fixed = {"position": np.array(5, np.int32), "lengths": np.array([13], np.int32)}
    return {p.value: fixed[p.role] if p.role in fixed else
            (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args}


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("entry", ["decode/deep", "prefill/deep", "head", "decode/bf16", "prefill/bf16"])
def test_the_device_runs_fp16_ne_work_and_meets_the_verifier(traced, entry, mode):
    before = partitioned(traced[entry][0], mode, shards=4 if entry.startswith("head") else 1)
    after = precision.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    for f in after.functions:
        (region,) = f.regions
        assert region.device == ("host" if any(op.kind == "host.predict" for op in f.ops) else "ne")
        if region.device == "ne":
            assert {v.dtype for v in f.values} <= {"fp16", "int4", "int8"}, {v.dtype for v in f.values}
    assert {s.dtype for s in after.states} <= {"fp16"}


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("entry", ["decode/deep", "prefill/deep", "head", "prefill/bf16"])
def test_the_fp16_module_stays_within_budget(traced, entry, mode):
    before = partitioned(traced[entry][0], mode, shards=4 if entry.startswith("head") else 1)
    after = precision.run(before)
    weights = P5.bind(before, store(traced, entry))
    f = before.functions[0]
    data = inputs(f, np.random.default_rng(1))
    mine = interp.run(before, f.name, data, weights)
    g = after.functions[0]
    theirs = interp.run(after, g.name, {q.value: data[p.value] for p, q in zip(f.args, g.args, strict=True)}, weights,
                        rounding="declared")
    n = 13 if entry.startswith("prefill") else None
    for p, q in zip(f.results, g.results, strict=True):
        a, b = mine[p.value], theirs[q.value]
        if p.role == "hidden_out" and n:
            a, b = a[..., :n], b[..., :n]                               # padded rows' outputs are not used
        err = float(np.abs(a - b).max() / np.abs(a).max())
        assert err <= BUDGET, f"{p.role} {p.state}: {err:.2e}"


def test_a_called_function_with_work_off_the_neural_engine_is_refused():
    f = ir.Function("seg", "block", [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")], [],
                    [ir.Value("x", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("y", (1, 4, 1, 1), "fp32", "bc1s")],
                    [ir.Op("op0", "mlx.Exp", ["x"], ["y"])])
    call = ir.Function("decode", "decode", [ir.Port("h", "hidden")], [ir.Port("o", "hidden_out")], [],
                       [ir.Value("h", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("o", (1, 4, 1, 1), "fp32", "bc1s")],
                       [ir.Op("call0", "host.predict", ["h"], ["o"], {"function": "seg"})])
    with pytest.raises(ValueError, match="mlx.Exp remain"):
        precision.run(ir.Module("lowered", {}, [call, f]))
