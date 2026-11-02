"""P11 `emit` for Core ML (step 1.5's check): every function a lowered step program calls, emitted in float32 with its
states as inputs and outputs and run by Core ML on the CPU only, equals the interpreter on the inputs the program gives
it. Nothing runs on the Neural Engine here."""
import numpy as np
import pytest

from soliton import interp, ir
from soliton.backends import coreml
from soliton.lower import stage
from soliton.lower import weights as P5


def store(traced, entry):
    return traced["store" + entry[entry.index("/"):] if "/" in entry else "store"]


def calls(module, weights, rng):
    """[(function, instance, {argument value id: array})] for each call of the module's step program, its operands as
    the program computes them from random hidden rows and states, position 5 and 13 real rows."""
    program = module.functions[0]
    values = program.value_map()
    fixed = {"position": np.array(5, np.int32), "lengths": np.array([13], np.int32)}
    data = {p.value: fixed[p.role] if p.role in fixed else
            (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float32) for p in program.args}
    predicts = [op for op in program.ops if op.kind == "host.predict"]
    seen = list(dict.fromkeys(o for op in predicts for o in op.operands))
    probe = ir.Function(program.name, program.entry, program.args,
                        [*program.results, *(ir.Port(o, f"probe{i}") for i, o in enumerate(seen))], program.states,
                        program.values, program.ops, program.regions)
    out = interp.run(ir.Module(module.stage, module.metadata, [probe, *module.functions[1:]], module.weights,
                               module.states, module.templates), program.name, data, weights)
    out.update({k: v for k, v in data.items() if k in seen})
    return [(op.attrs["function"], op.attrs.get("instance"),
             {p.value: np.asarray(out[o], np.float32) for p, o in zip(module.function(op.attrs["function"]).args,
                                                                      op.operands, strict=True)}) for op in predicts]


@pytest.mark.parametrize("mode", ["fp16", "exact"])
@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "decode/deep", "prefill/mixed", "head/mixed",
                                   "decode/gdn", "prefill/hd256", "prefill/bf16"])
def test_each_called_function_runs_on_the_cpu_as_the_interpreter_does(traced, entry, mode):
    """Within 1e-5 of each output's largest value (measured: at most 1.1e-6): Core ML's float32 CPU kernels sum in
    their own order."""
    module = stage.lower_module(traced[entry][0], mode, head_shards=4 if entry.startswith("head") else 1)
    weights = P5.bind(module, store(traced, entry))
    for name, instance, inputs in calls(module, weights, np.random.default_rng(0)):
        f = module.function(name)
        want = interp.run(module, name, inputs, weights, instance=instance)
        model = coreml.convert(coreml.emit(module, name, weights, instance, precision="fp32", states="io"), "fp32")
        got = model.predict({n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)})
        for p, n in zip(f.results, coreml.names(f.results, next_states=True), strict=True):
            a = want[p.value]
            np.testing.assert_allclose(got[n].reshape(a.shape), a, rtol=0, atol=1e-5 * float(np.abs(a).max()),
                                       err_msg=f"{name} {instance} {n}")
