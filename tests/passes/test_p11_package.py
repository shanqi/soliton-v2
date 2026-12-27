"""P11's packaging: one multifunction package per template instance holds its function from each entry point, the
weights stored once; each function, loaded from the package or from its compiled form on the CPU only, equals the
interpreter; the device build's entry points share their Core ML states; a package or compiled model replaces the old
one only once built. Nothing runs on the Neural Engine here."""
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


@pytest.mark.parametrize("mode", ["exact", "fp16", "lut4-g32", "lut4-g16-pc", "int8-pc"])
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


def test_the_device_build_shares_its_states_between_entry_points(traced, tmp_path):
    """The fp16 build with Core ML states: both functions declare the same states; run from the compiled package on the
    CPU only, prefill leaves its next states in them and decode computes from those, each within fp16's budget (2e-2)
    of the interpreter's declared rounding."""
    entries = {entry: stage.lower_module(traced[entry][0], "exact") for entry in ("decode", "prefill")}
    weights = P5.bind(entries["decode"], store(traced, "decode"))
    path = coreml.package(entries, "segment", weights, tmp_path / "segment0.mlpackage", "segment0")
    spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    functions = {f.name: f for f in spec.description.functions}
    assert set(functions) == {"decode", "prefill"}
    declared = {e: [(s.name, tuple(s.type.stateType.arrayType.shape)) for s in f.state] for e, f in functions.items()}
    assert [n for n, _ in declared["decode"]] == [f"{k}_{i}" for i in range(3) for k in ("conv", "recurrent")]
    assert declared["prefill"] == declared["decode"]
    compiled, held, state, written = coreml.compile_package(path), {n for n, _ in declared["decode"]}, None, {}
    for entry in ("prefill", "decode"):                 # the inputs the step program computes for its call
        ((name, instance, inputs),) = calls(entries[entry], weights, np.random.default_rng(7))
        f = entries[entry].function(name)
        ports = list(zip(f.args, coreml.names(f.args), strict=True))
        model = ct.models.CompiledMLModel(str(compiled), ct.ComputeUnit.CPU_ONLY, function_name=entry)
        if state is None:                               # prefill starts from the program's states
            state = model.make_state()
            for p, n in ports:
                if n in held:
                    state.write_state(n, inputs[p.value].astype(np.float16).astype(np.float32))
        else:                                           # decode, from the states prefill wrote
            inputs = {**inputs, **{p.value: written[n] for p, n in ports if n in held}}
        got = model.predict({n: inputs[p.value].astype(np.float16) for p, n in ports if n not in held}, state=state)
        want = interp.run(entries[entry], name, inputs, weights, instance=instance, rounding="declared")
        for p, n in zip(f.results, coreml.output_names(f), strict=True):
            kept = next((m for q, m in ports if m in held and q.state == p.state), None)
            a, b = want[p.value], state.read_state(kept) if kept else got[n]
            np.testing.assert_allclose(np.asarray(b, np.float32).reshape(a.shape), a, rtol=0,
                                       atol=2e-2 * float(np.abs(a).max()), err_msg=f"{entry} {n}")
        written = {n: np.asarray(state.read_state(n), np.float32) for n in held}


def test_paths_take_their_suffix_and_a_failed_rebuild_keeps_the_old_package(traced, tmp_path):
    entries = {"head": stage.lower_module(traced["head"][0], "fp16", head_shards=2)}
    weights = P5.bind(entries["head"], store(traced, "head"))
    with pytest.raises(coreml.EmitError, match="must end in .mlpackage"):
        coreml.package(entries, "head_shard_0", weights, tmp_path / "head_00")
    path = coreml.package(entries, "head_shard_0", weights, tmp_path / "head_00.mlpackage")
    before = size(path)
    with pytest.raises(coreml.EmitError, match="no data for weight"):
        coreml.package(entries, "head_shard_0", {}, path)
    assert size(path) == before and sorted(p.name for p in tmp_path.iterdir()) == ["head_00.mlpackage"]
    with pytest.raises(coreml.EmitError, match="must end in .mlmodelc"):
        coreml.compile_package(path, tmp_path)                          # the folder that holds it is left alone
    assert sorted(p.name for p in tmp_path.iterdir()) == ["head_00.mlpackage"]
    assert coreml.compile_package(path) == tmp_path / "head_00.mlmodelc"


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


def test_packaging_leaves_no_temporary_packages(traced, tmp_path, monkeypatch):
    """coremltools removes its own temporary packages only at exit (40 GB over the 27B's): packaging leaves none."""
    import tempfile
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    entries = {"head": stage.lower_module(traced["head"][0], "fp16", head_shards=2)}
    weights = P5.bind(entries["head"], store(traced, "head"))
    for _ in range(2):
        coreml.package(entries, "head_shard_0", weights, tmp_path / "head_00.mlpackage")
    assert list((tmp_path / "tmp").iterdir()) == [] and tempfile.tempdir == str(tmp_path / "tmp")
