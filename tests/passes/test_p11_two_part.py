"""P11 with the recurrent states in two halves (ADR-052; tiny-config conformance, author → trace → lower → emit → Core
ML on the CPU): in float32 as the interpreter runs the lowered function (test_p11_emit), and the fp16 device build, its
halves inputs and outputs too, as the interpreter's declared rounding runs it (test_p11_device). A low half is a
rounding residual, so it is compared as part of its pair: hi + lo against the interpreter's hi + lo. Nothing runs on
the Neural Engine here."""
import numpy as np
import pytest
from test_p11_device import BUDGET
from test_p11_emit import calls, store

from soliton import interp
from soliton.backends import coreml
from soliton.lower import stage
from soliton.lower import weights as P5

ENTRIES = [("decode", None), ("prefill", None), ("verify", None), ("verify", "states"), ("decode/ratio2", None),
           ("prefill/ratio2", None)]


def paired(f, values):
    """Each result by its port, a low half's added to its high half's: {port role and state: array}."""
    by_state = {p.state: values[i] for i, p in enumerate(f.results) if p.state is not None}
    out = {}
    for i, p in enumerate(f.results):
        if p.state is not None and "_lo[" in p.state:
            continue
        x = np.asarray(values[i], np.float64)
        if p.state is not None and p.state.replace("[", "_lo[") in by_state:
            x = x + np.asarray(by_state[p.state.replace("[", "_lo[")], np.float64)
        out[(p.role, p.state)] = x
    return out


def lowered_two_part(traced, entry, mode, variant):
    module = stage.lower_module(traced[entry][0], mode, variant=variant, decay="two_part")
    assert any("_lo[" in s.name for s in module.states)
    return module, P5.bind(module, store(traced, entry))


@pytest.mark.parametrize("mode", ["exact", "fp16"])
@pytest.mark.parametrize("entry, variant", ENTRIES)
def test_two_part_functions_run_on_the_cpu_as_the_interpreter_does(traced, entry, variant, mode):
    """Within 1e-5 of each output's largest value, every state a Core ML input and output (states="io")."""
    module, weights = lowered_two_part(traced, entry, mode, variant)
    for name, instance, inputs in calls(module, weights, np.random.default_rng(0)):
        f = module.function(name)
        want = interp.run(module, name, inputs, weights, instance=instance)
        model = coreml.convert(coreml.emit(module, name, weights, instance, precision="fp32", states="io"), "fp32")
        got = model.predict({n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)})
        a = paired(f, [want[p.value] for p in f.results])
        b = paired(f, [got[n].reshape(np.shape(want[p.value]))
                       for p, n in zip(f.results, coreml.output_names(f), strict=True)])
        for key, x in a.items():
            np.testing.assert_allclose(b[key], x, rtol=0, atol=1e-5 * float(np.abs(x).max()),
                                       err_msg=f"{name} {instance} {key}")


@pytest.mark.parametrize("mode", ["exact", "lut4-g32"])
@pytest.mark.parametrize("entry, variant", ENTRIES)
def test_two_part_functions_run_on_the_cpu_in_fp16_as_the_declared_rounding_does(traced, entry, variant, mode):
    """The device build: both halves inputs, their next values outputs; every output finite and within fp16's
    budget (test_p11_device's) of the declared rounding."""
    module, weights = lowered_two_part(traced, entry, mode, variant)
    for name, instance, inputs in calls(module, weights, np.random.default_rng(0)):
        f = module.function(name)
        want = interp.run(module, name, inputs, weights, instance=instance, rounding="declared")
        model = coreml.convert(coreml.emit(module, name, weights, instance), "fp16")
        spec = model.get_spec().description
        assert not spec.state and any("_lo_" in i.name for i in spec.input), name
        got = model.predict({n: inputs[p.value].astype(np.float16)
                             for p, n in zip(f.args, coreml.names(f.args), strict=True)})
        outs = []
        for p, n in zip(f.results, coreml.output_names(f), strict=True):
            assert np.isfinite(got[n]).all(), f"{name} {instance} {n}"
            outs.append(np.asarray(got[n], np.float32).reshape(np.shape(want[p.value])))
        a, b = paired(f, [want[p.value] for p in f.results]), paired(f, outs)
        for key, x in a.items():
            np.testing.assert_allclose(b[key], x, rtol=0, atol=BUDGET * float(np.abs(x).max()),
                                       err_msg=f"{name} {instance} {key}")
