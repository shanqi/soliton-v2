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
                                   "decode/gdn", "prefill/hd256", "prefill/bf16", "decode/hd256", "head/bf16",
                                   "prefill/deep", "decode/mixed"])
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
        for p, n in zip(f.results, coreml.output_names(f), strict=True):
            a = want[p.value]
            np.testing.assert_allclose(got[n].reshape(a.shape), a, rtol=0, atol=1e-5 * float(np.abs(a).max()),
                                       err_msg=f"{name} {instance} {n}")


def mil_ops(model):
    """The op types of a converted model's main function."""
    blocks = model.get_spec().mlProgram.functions["main"].block_specializations
    return [op.type for block in blocks.values() for op in block.operations]


@pytest.mark.parametrize("entry", ["decode", "prefill", "head"])
def test_the_device_build_runs_its_states_on_the_cpu_within_budget(traced, entry):
    """The fp16 build with Core ML states, its compressed int4 kernels intact, run on the CPU only: outputs and the
    states read back after the step within 2e-2 of the interpreter rounding every value to its declared dtype."""
    module = stage.lower_module(traced[entry][0], "exact", head_shards=4 if entry == "head" else 1)
    weights = P5.bind(module, store(traced, entry))
    kinds = {s.name: s.kind for s in module.states}
    for name, instance, inputs in calls(module, weights, np.random.default_rng(2))[:2]:
        f = module.function(name)
        model = coreml.convert(coreml.emit(module, name, weights, instance), "fp16")
        codes = sum(1 for v in f.values if (v.const or {}).get("exact") == "codes")
        assert mil_ops(model).count("constexpr_blockwise_shift_scale") == codes > 0
        want = interp.run(module, name, inputs, weights, instance=instance, rounding="declared")
        state = model.make_state()
        feed = {}
        for p, n in zip(f.args, coreml.names(f.args), strict=True):
            if p.state is not None and kinds.get(p.state) in ("conv", "recurrent"):
                state.write_state(n, inputs[p.value].astype(np.float32))
            else:
                feed[n] = inputs[p.value].astype(np.float16)
        got = model.predict(feed, state=state)
        for p, n in zip(f.results, coreml.output_names(f), strict=True):
            a = want[p.value]
            if p.state is not None and kinds.get(p.state) in ("conv", "recurrent"):
                b = state.read_state(next(m for q, m in zip(f.args, coreml.names(f.args), strict=True)
                                          if q.state == p.state))
            else:
                b = got[n]
            err = float(np.abs(b.reshape(a.shape) - a).max() / np.abs(a).max())
            assert err <= 2e-2, f"{name} {p.role} {p.state}: {err:.2e}"


def _function(values, ops, args, results, states=()):
    f = ir.Function("f", "block", args, results, [s.name for s in states], values, ops)
    return ir.Module("lowered", {}, [f], [], list(states))


def _run(module, inputs):
    model = coreml.convert(coreml.emit(module, "f", {}, precision="fp32", states="io"), "fp32")
    f = module.function("f")
    got = model.predict({n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)})
    return {p.value: got[n] for p, n in zip(f.results, coreml.output_names(f), strict=True)}


def test_a_matmul_by_a_value_made_of_constants_transposes_it_first():
    """y = sqrt(c), transposed by the matmul: Core ML's CPU computes a matmul by a constant with transpose_y wrong, and
    MIL folds sqrt(c) into one."""
    c = np.abs(np.random.default_rng(3).standard_normal((1, 2, 5, 3))).astype(np.float32) + 0.1
    values = [ir.Value("x", (1, 2, 4, 3), "fp32", "bc1s"), ir.Value("c", c.shape, "fp32", const={"inline": c.tolist()}),
              ir.Value("y", c.shape, "fp32"), ir.Value("z", (1, 2, 4, 5), "fp32", "bc1s")]
    ops = [ir.Op("op0", "ne.sqrt", ["c"], ["y"]), ir.Op("op1", "ne.matmul", ["x", "y"], ["z"], {"transpose_y": True})]
    module = _function(values, ops, [ir.Port("x", "hidden")], [ir.Port("z", "hidden_out")])
    x = np.random.default_rng(4).standard_normal((1, 2, 4, 3)).astype(np.float32)
    np.testing.assert_allclose(_run(module, {"x": x})["z"], x @ np.swapaxes(np.sqrt(c), -1, -2), rtol=1e-5, atol=1e-6)


def test_outputs_may_be_an_input_or_a_constant_and_names_stay_unique():
    values = [ir.Value("a", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("b", (1, 4, 1, 1), "fp32", "bc1s"),
              ir.Value("c", (1, 4, 1, 1), "fp32", "bc1s"), ir.Value("k", (1, 4, 1, 1), "fp32", const={
                  "inline": [[[[0.5]]] * 4]}), ir.Value("s", (1, 4, 1, 1), "fp32", "bc1s")]
    ops = [ir.Op("op0", "ne.add", ["a", "b"], ["s"])]
    args = [ir.Port("a", "h"), ir.Port("b", "h"), ir.Port("c", "h_1")]
    module = _function(values, ops, args, [ir.Port("s", "h"), ir.Port("a", "copy"), ir.Port("k", "half")])
    f = module.function("f")
    assert len(set(coreml.names(f.args))) == 3 and not set(coreml.output_names(f)) & set(coreml.names(f.args))
    rng = np.random.default_rng(5)
    data = {v: rng.standard_normal((1, 4, 1, 1)).astype(np.float32) for v in "abc"}
    got = _run(module, data)
    np.testing.assert_allclose(got["s"], data["a"] + data["b"], rtol=1e-6)
    np.testing.assert_array_equal(got["a"], data["a"])
    np.testing.assert_array_equal(got["k"], np.full((1, 4, 1, 1), 0.5, np.float32))


@pytest.mark.parametrize("results, message", [("states only", "needs an output"), ("twice", "more than one result")])
def test_functions_core_ml_cannot_hold_are_refused(results, message):
    states = [ir.StateDecl("conv[0]", "conv", (1, 4, 1, 1), "fp16", "fixed", "overwrite")]
    values = [ir.Value("h", (1, 4, 1, 1), "fp16", "bc1s"), ir.Value("st", (1, 4, 1, 1), "fp16", "bc1s"),
              ir.Value("n", (1, 4, 1, 1), "fp16", "bc1s")]
    ops = [ir.Op("op0", "ne.add", ["h", "st"], ["n"])]
    out = [ir.Port("n", "conv_out", "conv[0]")] + ([ir.Port("st", "again", "conv[0]"), ir.Port("n", "hidden_out")]
                                                   if results == "twice" else [])
    module = _function(values, ops, [ir.Port("h", "hidden"), ir.Port("st", "conv", "conv[0]")], out, states)
    with pytest.raises(coreml.EmitError, match=message):
        coreml.emit(module, "f", {})
