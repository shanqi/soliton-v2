"""P11's packaging: one multifunction package per template instance holds its function from each entry point, the
weights stored once; each function, loaded from the package or from its compiled form on the CPU only, equals the
interpreter. Nothing runs on the Neural Engine here."""
import coremltools as ct
import numpy as np
import pytest
from test_p11_emit import calls, store

from soliton import interp
from soliton.backends import coreml
from soliton.lower import stage
from soliton.lower import weights as P5


def size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@pytest.mark.parametrize("mode", ["exact", "fp16"])
def test_a_segment_instance_packages_decode_and_prefill_together(traced, tmp_path, mode):
    entries = {entry: stage.lower_module(traced[entry][0], mode) for entry in ("decode", "prefill")}
    weights = P5.bind(entries["decode"], store(traced, "decode"))
    path = coreml.package(entries, "segment", weights, tmp_path / "segment0.mlpackage", "segment0", "fp32", "io")
    alone = [coreml.package({entry: module}, "segment", weights, tmp_path / f"{entry}.mlpackage", "segment0", "fp32",
                            "io") for entry, module in entries.items()]
    assert size(path) < 0.7 * sum(size(a) for a in alone), (size(path), [size(a) for a in alone])  # weights once
    compiled = coreml.compile_package(path)
    assert compiled.is_dir()
    for entry, module in entries.items():
        (name, instance, inputs), *_ = calls(module, weights, np.random.default_rng(1))
        f = module.function(name)
        want = interp.run(module, name, inputs, weights, instance=instance)
        feed = {n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)}
        for model in (ct.models.MLModel(str(path), function_name=entry, compute_units=ct.ComputeUnit.CPU_ONLY),
                      ct.models.CompiledMLModel(str(compiled), ct.ComputeUnit.CPU_ONLY, function_name=entry)):
            got = model.predict(feed)
            for p, n in zip(f.results, coreml.output_names(f), strict=True):
                a = want[p.value]
                np.testing.assert_allclose(got[n].reshape(a.shape), a, rtol=0, atol=1e-5 * float(np.abs(a).max()),
                                           err_msg=f"{entry} {n}")


def test_the_device_build_packages_and_compiles(traced, tmp_path):
    """The fp16 build with Core ML states: packaged and compiled, not run."""
    entries = {entry: stage.lower_module(traced[entry][0], "exact") for entry in ("decode", "prefill")}
    weights = P5.bind(entries["decode"], store(traced, "decode"))
    path = coreml.package(entries, "segment", weights, tmp_path / "segment0.mlpackage", "segment0")
    spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    functions = {f.name: f for f in spec.description.functions}
    assert set(functions) == {"decode", "prefill"}
    assert [s.name for s in functions["decode"].state] == [f"{k}_{i}" for i in range(3) for k in ("conv", "recurrent")]
    assert coreml.compile_package(path).is_dir()


def test_packages_are_named_by_segment_instance_and_head_shard():
    assert coreml.package_name("segment", "segment3") == "sb03"
    assert coreml.package_name("segment_b", "segment15") == "sb15"
    assert coreml.package_name("head_shard_12", None) == "head_12"
    for function, instance in (("segment", None), ("head", None), ("segment", "layer0")):
        with pytest.raises(coreml.EmitError, match="neither a segment instance nor a head shard"):
            coreml.package_name(function, instance)


def test_two_modules_that_would_share_a_package_function_are_refused(traced):
    head = stage.lower_module(traced["head"][0], "fp16", head_shards=2)
    packages, calls = coreml.plan({"head@S1.ir.json": head})
    assert packages == {f"head_0{j}": {"head": ("head@S1.ir.json", f"head_shard_{j}", None)} for j in range(2)}
    with pytest.raises(coreml.EmitError, match="would hold two functions named head"):
        coreml.plan({"head@S1.ir.json": head, "head@S1,again.ir.json": head})
