"""P11's device build (fp16, the conv and recurrent states inputs and their next values outputs), as the Neural Engine
takes it, run by Core ML on the CPU only: within fp16's budget of the interpreter's declared rounding, which rounds
every value to its declared dtype and flushes subnormals, the next states included; in `exact`, each codes view is one
compressed int4 or int8 kernel, in `lut4-g32` each palettized constant one table lookup, in `int8-pc` (and for an
int8-pc LM head in a lut4-g32 build) each scaled constant one int8 kernel with a scale per row. Every new graph runs
here before any Neural Engine run. Nothing runs on the Neural Engine here."""
import numpy as np
import pytest
from test_p11_emit import calls, mil_ops, store

from soliton import interp
from soliton.backends import coreml
from soliton.lower import stage
from soliton.lower import weights as P5

BUDGET = 2e-2      # of each output's largest value, the end-to-end test's fp16 budget (measured: at most 9.4e-3, in
                   # prefill; decode 6.5e-3, the head shards 4.3e-3)


@pytest.mark.parametrize("mode", ["exact", "fp16", "lut4-g32", "lut4-g16-pc", "int8-pc"])
@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "decode/gdn", "prefill/gdn", "decode/hd256",
                                   "prefill/hd256", "prefill/bf16", "decode/deep", "prefill/mixed", "head/mixed",
                                   "mtp.extend", "mtp.draft", "decode/ratio2", "prefill/ratio2"])
def test_each_called_function_runs_on_the_cpu_in_fp16_as_the_declared_rounding_does(traced, entry, mode):
    runs_in_fp16_as_declared(traced, entry, mode)


@pytest.mark.parametrize("entry", ["head", "head/mixed", "head/bf16"])
def test_a_mixed_head_runs_on_the_cpu_in_fp16_as_the_declared_rounding_does(traced, entry):
    """lut4-g32 with the LM head int8-pc, as the 27B's mixed build: each shard one int8 kernel. The head module's
    only projection is the head, so it lowers alike in every mode."""
    runs_in_fp16_as_declared(traced, entry, "lut4-g32", ("lm_head",))


def runs_in_fp16_as_declared(traced, entry, mode, int8=(), variant=None):
    module = stage.lower_module(traced[entry][0], mode, head_shards=4 if entry.startswith("head") else 1, int8=int8,
                                variant=variant)
    weights = P5.bind(module, store(traced, entry))
    for name, instance, inputs in calls(module, weights, np.random.default_rng(0)):
        f = module.function(name)
        want = interp.run(module, name, inputs, weights, instance=instance, rounding="declared")
        model = coreml.convert(coreml.emit(module, name, weights, instance), "fp16")
        codes = sum(1 for v in f.values if (v.const or {}).get("exact") == "codes")
        scaled = sum(1 for v in f.values if v.dtype == "int8" and "exact" not in v.const)
        palettized = sum(1 for v in f.values if v.dtype in ("uint2", "uint4"))
        assert mil_ops(model).count("constexpr_blockwise_shift_scale") == codes + scaled, name
        lookups = mil_ops(model).count("constexpr_lut_to_dense") + mil_ops(model).count("constexpr_lut_to_sparse")
        assert lookups == palettized, name
        if mode == "exact" and not int8:
            assert codes > 0, name
        if mode.startswith("lut4") and not int8:            # lut4-g16-pc scales an 8-bit weight per row
            assert palettized + (scaled if mode.endswith("-pc") else 0) > 0, name
        if mode == "int8-pc" or int8:
            assert scaled > 0, name
        assert not model.get_spec().description.state, name
        got = model.predict({n: inputs[p.value].astype(np.float16)
                             for p, n in zip(f.args, coreml.names(f.args), strict=True)})
        for p, n in zip(f.results, coreml.output_names(f), strict=True):
            a, out = want[p.value], got[n]
            assert np.isfinite(out).all(), f"{name} {instance} {n}"
            np.testing.assert_allclose(np.asarray(out, np.float32).reshape(a.shape), a, rtol=0,
                                       atol=BUDGET * float(np.abs(a).max()), err_msg=f"{name} {instance} {n}")
