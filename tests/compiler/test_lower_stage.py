"""`soliton lower` (stage 3 in 02-workflow.md) on the tiny checkpoint: lowered/text/ holds, per traced module, the step
program and the functions it calls, each passing the verifier with its Neural Engine rules; lowered/coreml/ holds P11's
packages, one per segment instance and head shard, compiled; a new run replaces the old output whole, and a workspace
with nothing traced, or a checkpoint other than the authored one, is refused with a message. Core ML runs on the CPU
only here."""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
from collections import Counter

import coremltools as ct
import jsonschema
import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from soliton import cli, interp, ir
from soliton.backends import coreml
from soliton.lower import weights as P5
from soliton.models.gemma4.tests import configs as gemma4_configs
from soliton.models.qwen3_5.tests.configs import write_tiny, write_tiny_drafter

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json").read_text())


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.add_author(subparsers)
    cli.add_trace(subparsers)
    cli.add_lower(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


@pytest.fixture(scope="module")
def traced_work(tmp_path_factory):
    checkpoint = write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16)
    work = tmp_path_factory.mktemp("work") / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1", "--no-check") == 0
    return work


@pytest.mark.parametrize("mode", ["exact", "fp16", "lut4-g32", "lut4-g16-pc", "int8-pc"])
def test_lower_writes_a_verified_program_per_traced_module(traced_work, mode, capsys):
    assert run("lower", traced_work, "--mode", mode, "--head-shards", "4") == 0
    out = capsys.readouterr().out
    lowered = traced_work / "lowered" / "text"
    assert sorted(p.name for p in lowered.iterdir()) == ["decode@S1,T128.ir.json", "head@S1.ir.json",
                                                         "prefill@S64,T128.ir.json"]
    assert "decode@S1,T128: program decode: 1 calls (segment × 1" in out and "head@S1: program head: 4 calls" in out
    for path in lowered.iterdir():
        module = ir.loads(path.read_text())
        assert ir.verify(module) == [], path.name
        census = ir.transposes(module)          # 2 per attention block, 1 per DeltaNet block in prefill: 1 and 3 here
        assert all(reason for *_, reason in census), census
        assert len(census) == {"decode": 2, "prefill": 5, "head": 0}[path.name.partition("@")[0]], path.name
        jsonschema.validate(ir.to_dict(module), SCHEMA)
        program = module.functions[0]
        assert program.regions[0].device == "host" and all(f.regions[0].device == "ne" for f in module.functions[1:])
    decode = ir.loads((lowered / "decode@S1,T128.ir.json").read_text())
    kinds = Counter(op.kind for f in decode.functions[1:] for op in f.ops)
    assert ("ne.grouped_conv1x1" in kinds) == (mode == "exact")
    assert any(v.dtype == "uint4" for f in decode.functions[1:] for v in f.values) == mode.startswith("lut4")
    assert any((v.const or {}).get("palette") == "scales" for f in decode.functions[1:] for v in f.values) == \
        (mode == "lut4-g16-pc")
    assert any(v.dtype == "int8" and "exact" not in v.const for f in decode.functions[1:] for v in f.values
               if v.weight is not None) == (mode == "int8-pc")
    assert sorted(p.name for p in traced_work.iterdir()) == ["authored", "lowered", "traced"]


def calibration_file(path, work, drop=None, **metadata):
    """A soliton-calibration file of random mean squares for every projection the workspace's traced modules hold."""
    widths = {}
    for module in (ir.loads(p.read_text()) for p in (work / "traced" / "text").glob("*.ir.json")):
        for w in module.weights:
            if w.source_format["kind"] == "affine":
                widths[w.path] = w.shape[1] * 32 // w.source_format["bits"]
    rng = np.random.default_rng(0)
    save_file({p: rng.uniform(0, 4, n).astype(np.float32) ** 2 for p, n in sorted(widths.items()) if p != drop}, path,
              metadata={"format": "soliton-calibration", "format_version": "1", "statistic": "mean_square",
                        "dataset": "random", **metadata})
    return path


def program_calls(module, weights):
    """{(function, instance): {argument value id: array}} for the calls of the module's step program, their operands as
    the program computes them from hidden rows N(0, 0.25), states and caches N(0, 0.25), position 5 and 13 real rows
    (test_p11_emit's inputs)."""
    rng = np.random.default_rng(1)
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
    return {(op.attrs["function"], op.attrs.get("instance")):
            {p.value: np.asarray(out[o], np.float32) for p, o in zip(module.function(op.attrs["function"]).args,
                                                                     op.operands, strict=True)} for op in predicts}


@pytest.mark.parametrize("int8", [(), ("--int8", "lm_head")])
def test_a_lut_package_computes_what_its_calibrated_tables_hold(traced_work, tmp_path, int8):
    """Every function of the lut4-g32 packages, on Core ML's CPU in fp16 with the inputs its step program makes, is
    finite and within fp16's budget of the interpreter rounding as declared, on the weights P5 encodes from the same
    statistics: the back end hands a package's entry points, and the head shards their one weight, what the encoder
    makes of them. With `--int8 lm_head` (the mixed build) the head's shards are int8-pc and the rest as before."""
    stats = calibration_file(tmp_path / "stats.safetensors", traced_work)
    assert run("lower", traced_work, "--mode", "lut4-g32", "--calibration", stats, *int8) == 0
    head = ir.loads((traced_work / "lowered" / "text" / "head@S1.ir.json").read_text())
    affine = {w.path: w.target_encoding for w in head.weights if w.source_format["kind"] == "affine"}
    assert affine == {"language_model.lm_head.weight": "int8-pc" if int8 else "lut4-g32"}
    out = traced_work / "lowered" / "coreml"
    index = json.loads((out / "functions.json").read_text())
    assert index["fidelity"] == {"mode": "lut4-g32", "int8": ["lm_head"] if int8 else [], "decay": "two_part"}
    store, importance = cli.weight_store(traced_work), cli.calibration(stats)[0]
    checked = 0
    for pkg, info in sorted(index["packages"].items()):
        for fname, desc in info["functions"].items():
            module = ir.loads((traced_work / "lowered" / "text" / desc["module"]).read_text())
            f = module.function(desc["function"])
            weights = P5.bind(module, store, importance)
            args = program_calls(module, weights)[desc["function"], desc["instance"]]
            want = interp.run(module, desc["function"], args, weights, instance=desc["instance"], rounding="declared")
            model = ct.models.CompiledMLModel(str(out / info["compiled"]), ct.ComputeUnit.CPU_ONLY,
                                              function_name=fname)
            got = model.predict({n: args[p.value].astype(np.float16) for p, n in zip(f.args, desc["args"],
                                                                                    strict=True)})
            results = {p.state or n: (n, want[p.value], np.asarray(got[n], np.float32).reshape(want[p.value].shape))
                       for p, n in zip(f.results, desc["results"], strict=True)}
            for key, (n, a, mine) in results.items():
                assert np.isfinite(a).all() and np.isfinite(mine).all(), (pkg, fname, n)
                if "_lo[" in key:               # a rounding residual, compared as part of its pair: hi + lo
                    continue
                if (low := key.replace("[", "_lo[")) in results:
                    a, mine = a + results[low][1], mine + results[low][2]
                np.testing.assert_allclose(mine, a, rtol=0, atol=2e-2 * float(np.abs(a).max()),
                                           err_msg=f"{pkg} {fname} {n}")
                checked += 1
    assert checked >= 6


def test_the_back_end_holds_one_packages_weights_at_a_time():
    """A package's second entry point reuses the weights the first encoded; the next package's are encoded only once
    the last one's that it does not read are dropped."""
    held, seen = {}, []

    def encode(missing):
        seen.append((sorted(missing), sorted(held)))
        return {k: f"data {k}" for k in missing}
    assert cli.reuse(held, ["a", "b"], encode) == {"a": "data a", "b": "data b"}
    assert cli.reuse(held, ["b", "a"], encode) == {"b": "data b", "a": "data a"}
    assert cli.reuse(held, ["c", "a"], encode) == {"c": "data c", "a": "data a"}
    assert seen == [(["a", "b"], []), ([], ["a", "b"]), (["c"], ["a"])] and sorted(held) == ["a", "c"]


def test_lower_weights_a_lut_modes_tables_by_its_calibration(traced_work, tmp_path, capsys):
    """functions.json records the statistics (with the file's digest); a file that is not one, one without a
    palettized weight, or statistics for a mode with no tables are refused."""
    stats = calibration_file(tmp_path / "stats.safetensors", traced_work)
    assert run("lower", traced_work, "--mode", "lut4-g32", "--calibration", stats) == 0
    index = json.loads((traced_work / "lowered" / "coreml" / "functions.json").read_text())
    assert index["calibration"]["sha256"] == "sha256:" + hashlib.sha256(stats.read_bytes()).hexdigest()
    assert index["calibration"]["statistic"] == "mean_square" and index["calibration"]["dataset"] == "random"
    assert "unweighted" not in index["calibration"]                  # no drafter: the record is as before
    capsys.readouterr()
    path = "language_model.model.layers.0.mlp.down_proj.weight"
    assert run("lower", traced_work, "--mode", "lut4-g32", "--calibration",
               calibration_file(tmp_path / "short.safetensors", traced_work, drop=path)) == 1
    assert f"no entry for {path}" in capsys.readouterr().err
    assert run("lower", traced_work, "--mode", "lut4-g32", "--calibration",
               calibration_file(tmp_path / "other.safetensors", traced_work, statistic="max_abs")) == 1
    assert "not soliton-calibration mean squares" in capsys.readouterr().err
    assert run("lower", traced_work, "--mode", "exact", "--calibration", stats) == 2
    assert "takes none" in capsys.readouterr().err
    assert run("lower", traced_work, "--mode", "lut4-g32", "--calibration", stats, "--backend", "none") == 2
    assert "writes none" in capsys.readouterr().err
    (tmp_path / "junk.safetensors").write_bytes(b"not a file")
    assert run("lower", traced_work, "--mode", "lut4-g32", "--calibration", tmp_path / "junk.safetensors") == 1
    assert "not a calibration file" in capsys.readouterr().err
    assert run("lower", traced_work, "--mode", "lut4-g32") == 0
    assert json.loads((traced_work / "lowered" / "coreml" / "functions.json").read_text())["calibration"] is None
    assert run("lower", traced_work, "--mode", "int8-pc", "--calibration", stats) == 2
    assert "int8-pc takes none" in capsys.readouterr().err


def test_an_int8_selector_that_chooses_nothing_is_refused(traced_work, tmp_path, capsys):
    """`--int8 lm_head` over traced modules none of which makes logits (no head traced) fails before the back end runs,
    leaving lowered/ as it was; an unknown selector is refused by the parser."""
    work = tmp_path / "w"
    shutil.copytree(traced_work / "authored", work / "authored")
    shutil.copytree(traced_work / "traced", work / "traced")
    (work / "traced" / "text" / "head@S1.ir.json").unlink()
    assert run("lower", work, "--int8", "lm_head") == 1
    assert "the int8 selector lm_head chooses no weight in" in capsys.readouterr().err
    assert sorted(p.name for p in work.iterdir()) == ["authored", "traced"]
    with pytest.raises(SystemExit):
        run("lower", work, "--int8", "mlp")


def test_verify_states_without_a_traced_verify_module_is_refused_before_lowering(traced_work, tmp_path, capsys,
                                                                                monkeypatch):
    """`--verify-states` over traced modules without a verify module fails before any module is lowered, leaving
    lowered/ as it was."""
    from soliton.lower import stage
    work = tmp_path / "w"
    shutil.copytree(traced_work / "authored", work / "authored")
    shutil.copytree(traced_work / "traced", work / "traced")
    lowered = []
    monkeypatch.setattr(stage, "lower_module", lambda *a, **k: lowered.append(a) or pytest.fail("lowered a module"))
    assert run("lower", work, "--verify-states") == 1
    assert "holds no verify module for --verify-states" in capsys.readouterr().err
    assert lowered == [] and sorted(p.name for p in work.iterdir()) == ["authored", "traced"]


def test_lower_takes_entry_points_at_several_kv_capacities(tmp_path, capsys):
    """Each KV capacity has KV buffers of its own shape; the DeltaNet states, one buffer for all, still agree."""
    (tmp_path / "tiny").mkdir()
    checkpoint = write_tiny(tmp_path / "tiny", mx.bfloat16)
    work = tmp_path / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "decode=1,256",
               "--shape", "prefill=64,128", "--no-check") == 0
    assert run("lower", work) == 0, capsys.readouterr().err
    assert sorted(p.name for p in (work / "lowered" / "text").iterdir()) == [
        "decode@S1,T128.ir.json", "decode@S1,T256.ir.json", "prefill@S64,T128.ir.json"]
    index = json.loads((work / "lowered" / "coreml" / "functions.json").read_text())
    assert list(index["packages"]["sb00"]["functions"]) == ["decode_t128", "decode_t256", "prefill_t128"]


def test_lower_writes_a_core_ml_package_per_segment_instance_and_head_shard(traced_work):
    """Each package holds its instance's function from every module that calls it, compiled beside it; functions.json
    names the package and function of every call and each function's ports as the model has them; the device build
    (fp16) holds no Core ML state, its conv and recurrent states inputs and their next values outputs, and runs on the
    CPU."""
    assert run("lower", traced_work, "--mode", "exact") == 0
    out = traced_work / "lowered" / "coreml"
    shards = [f"head_{j:02d}" for j in range(4)]
    assert sorted(p.name for p in out.iterdir()) == ["compiled", "functions.json",
                                                     *(f"{n}.mlpackage" for n in [*shards, "sb00"])]
    assert sorted(p.name for p in (out / "compiled").iterdir()) == [f"{n}.mlmodelc" for n in [*shards, "sb00"]]
    index = json.loads((out / "functions.json").read_text())
    assert index["calls"] == {"decode@S1,T128.ir.json": [{"package": "sb00", "function": "decode_t128"}],
                              "head@S1.ir.json": [{"package": n, "function": "head"} for n in shards],
                              "prefill@S64,T128.ir.json": [{"package": "sb00", "function": "prefill_t128"}]}
    decode = index["packages"]["sb00"]["functions"]["decode_t128"]
    assert (decode["function"], decode["instance"]) == ("segment", "segment0")
    for name, package in index["packages"].items():
        spec = ct.models.MLModel(str(out / package["package"]), skip_model_load=True).get_spec()
        assert [f.name for f in spec.description.functions] == list(package["functions"]), name
        for f in spec.description.functions:                # by name: Core ML may list outputs in its own order
            described = package["functions"][f.name]
            assert [{p.name for p in ports} for ports in (f.input, f.output, f.state)] == \
                [set(described[k]) for k in ("inputs", "outputs", "states")], (name, f.name)
    assert not any(f["states"] for p in index["packages"].values() for f in p["functions"].values())
    states = [f"{k}_{i}" for i in range(3) for k in ("conv", "recurrent", "recurrent_lo")]     # two-part, the default
    assert [n for n in decode["inputs"] if n in states] == states
    assert {f"{n}_next" for n in states} <= set(decode["outputs"])
    module = ir.loads((traced_work / "lowered" / "text" / "decode@S1,T128.ir.json").read_text())
    f = module.function("segment")
    model = ct.models.CompiledMLModel(str(out / "compiled" / "sb00.mlmodelc"), ct.ComputeUnit.CPU_ONLY,
                                      function_name="decode_t128")
    rng, values = np.random.default_rng(0), f.value_map()
    feed = {n: (rng.standard_normal(values[p.value].shape) * 0.5).astype(np.float16)
            for p, n in zip(f.args, coreml.names(f.args), strict=True) if n in decode["inputs"]}
    got = model.predict(feed)
    assert set(got) == set(decode["outputs"]) and all(np.isfinite(a).all() for a in got.values())


def test_lower_can_stop_at_the_ir_and_refuses_another_checkpoint(traced_work, tmp_path, capsys):
    assert run("lower", traced_work, "--backend", "none") == 0
    assert sorted(p.name for p in (traced_work / "lowered").iterdir()) == ["text"]
    (tmp_path / "other").mkdir()
    other = write_tiny(tmp_path / "other", mx.float32)
    assert run("lower", traced_work, "--checkpoint", other) == 1
    assert "is not the checkpoint" in capsys.readouterr().err
    assert sorted(p.name for p in (traced_work / "lowered").iterdir()) == ["text"]     # the old output stays


def test_lower_refuses_a_checkpoint_whose_weights_changed_since_the_trace(tmp_path, capsys):
    """The spec pins the checkpoint's path and config, not its bytes: each weight is held to the trace's content hash,
    so weights rewritten in place (names, dtypes, shapes and config.json unchanged) are refused."""
    (tmp_path / "tiny").mkdir()
    checkpoint = write_tiny(tmp_path / "tiny", mx.bfloat16)
    work = tmp_path / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "head=1", "--no-check") == 0
    path = str(checkpoint / "model.safetensors")
    changed = {k: v * 1.5 + 0.01 if mx.issubdtype(v.dtype, mx.floating) else v for k, v in mx.load(path).items()}
    mx.eval(list(changed.values()))
    mx.save_safetensors(path, changed)
    assert run("lower", work) == 1
    assert "the checkpoint's bytes are not the ones traced" in capsys.readouterr().err
    assert not (work / "lowered").exists()


def test_lower_needs_the_traced_modules(tmp_path, capsys):
    assert run("lower", tmp_path / "empty") == 1
    assert "run soliton trace first" in capsys.readouterr().err


def test_lower_refuses_a_count_that_is_not_positive(traced_work, capsys):
    assert run("lower", traced_work, "--head-shards", "0") == 2
    assert "positive" in capsys.readouterr().err


# Each family's tiny checkpoint at a real model's widths, and how many functions its packages have.
WIDER = {
    "qwen3_5": (write_tiny, {"hidden_size": 2048, "intermediate_size": 6144, "vocab_size": 16384}, 6),
    "gemma4": (gemma4_configs.write_tiny, {
        "hidden_size": 1536, "intermediate_size": 2048, "num_attention_heads": 8, "head_dim": 256,
        "global_head_dim": 512, "hidden_size_per_layer_input": 256, "vocab_size": 16384,
        "vocab_size_per_layer_input": 16384}, 12)}


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
@pytest.mark.parametrize("family", sorted(WIDER))
def test_every_function_of_a_wider_bundle_is_planned_on_the_neural_engine(tmp_path, family):
    """Step 1.5's residency check, from Core ML's compute plan (nothing runs): at 8× the tiny model's width, or at
    Gemma 4 E2B's and its head dimensions, every function of every package is planned wholly on the Neural Engine. At
    the tiny width every op is supported there too, but the plan keeps the decode and head functions on the CPU, as it
    keeps small graphs (EXP-0007)."""
    from soliton_harness import hardware
    try:
        if not hardware.driver_path().exists():
            pytest.skip("no bench driver at the configured path")
    except hardware.HardwareError as exc:
        pytest.skip(f"no plan here: {exc}")
    (tmp_path / "wide").mkdir()
    write, config, functions = WIDER[family]
    checkpoint = write(tmp_path / "wide", mx.bfloat16, **config)
    work = tmp_path / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1", "--no-check") == 0
    assert run("lower", work) == 0
    out = work / "lowered" / "coreml"
    index = json.loads((out / "functions.json").read_text())
    planned = {}
    for name, package in index["packages"].items():
        for function in package["functions"]:
            proc = subprocess.run([sys.executable, "-m", "soliton_harness.cli", "placement",
                                   str(out / package["package"]), "--function", function, "--levels", "plan",
                                   "--store", str(tmp_path / "store")], capture_output=True, text=True)
            planned[name, function] = "plan: neural_engine 100.0%" in proc.stdout and \
                "verdict: ne_planned" in proc.stdout
    assert len(planned) == functions and all(planned.values()), planned


@pytest.fixture(scope="module")
def drafted_work(tmp_path_factory):
    """The tiny checkpoint with its MTP drafter, traced at decode and the head, the drafter at extend, draft and its
    bare head at their rows."""
    checkpoint = write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16)
    drafter = write_tiny_drafter(tmp_path_factory.mktemp("drafter"), dtype=mx.bfloat16)
    work = tmp_path_factory.mktemp("work") / "w"
    assert run("author", checkpoint, "-w", work, "--component", f"mtp={drafter}") == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "head=1",
               "--shape", "mtp.extend=8,128", "--shape", "mtp.draft=1,128", "--shape", "mtp.head=1",
               "--shape", "mtp.head=8", "--no-check") == 0
    return work


@pytest.mark.parametrize("mode, int8", [("exact", ()), ("lut4-g32", ("lm_head",))])
def test_the_drafter_lowers_beside_the_text_its_head_in_lut4_g32(drafted_work, mode, int8, capsys):
    """lowered/mtp/ holds the drafter's programs, each passing the verifier; its packages are `mtp_sb00` and
    `mtp_head_<NN>`; its bare head is lut4-g32 in every mode and the int8 selectors, the text's, never reach it."""
    argv = [a for s in int8 for a in ("--int8", s)]
    assert run("lower", drafted_work, "--mode", mode, *argv, "--head-shards", "2") == 0
    out = capsys.readouterr().out
    assert "mtp/extend@S8,T128: program extend: 1 calls (segment × 1" in out
    assert "mtp/head@S8: program head: 2 calls" in out
    lowered = drafted_work / "lowered" / "mtp"
    assert sorted(p.name for p in lowered.iterdir()) == ["draft@S1,T128.ir.json", "extend@S8,T128.ir.json",
                                                         "head@S1.ir.json", "head@S8.ir.json"]
    for path in lowered.iterdir():
        module = ir.loads(path.read_text())
        assert ir.verify(module) == [], path.name
        jsonschema.validate(ir.to_dict(module), SCHEMA)
        assert module.metadata["trace"]["component"] == "mtp"
    head = ir.loads((lowered / "head@S1.ir.json").read_text())
    assert {w.target_encoding for w in head.weights} == {"lut4-g32"}
    text_head = ir.loads((drafted_work / "lowered" / "text" / "head@S1.ir.json").read_text())
    lm_head = next(w for w in text_head.weights if w.path == "language_model.lm_head.weight")
    assert lm_head.target_encoding == ("int8-pc" if int8 else "exact")
    extend = ir.loads((lowered / "extend@S8,T128.ir.json").read_text())
    projections = {w.target_encoding for w in extend.weights if w.path.startswith("mtp.") and "norm" not in w.path}
    assert projections == {"exact" if mode == "exact" else "lut4-g32"}
    program = extend.functions[0]
    assert [p.role for p in program.args][:2] == ["hidden", "embeddings"]
    index = json.loads((drafted_work / "lowered" / "coreml" / "functions.json").read_text())
    assert sorted(index["packages"]) == ["head_00", "head_01", "mtp_head_00", "mtp_head_01", "mtp_sb00", "sb00"]
    assert sorted(index["packages"]["mtp_sb00"]["functions"]) == ["draft_t128", "extend_t128"]
    assert index["calls"]["mtp/extend@S8,T128.ir.json"] == [{"package": "mtp_sb00", "function": "extend_t128"}]
    assert sorted(index["packages"]["mtp_head_00"]["functions"]) == ["head", "head_s8"]


def test_the_statistics_weigh_the_texts_tables_and_not_the_drafters(drafted_work, tmp_path, monkeypatch):
    """Calibration statistics are the main model's own inputs, so `--calibration` weighs the text's palettized tables
    alone; the drafter's (whose head reads the drafter's output) weigh every value alike, and the statistics need no
    entry for them."""
    stats = calibration_file(tmp_path / "stats.safetensors", drafted_work)       # the text's weights only
    weighted, stock = [], P5.bind

    def recording(module, store, importance=None):
        weighted.append((module.metadata["trace"].get("component", "text"), importance is not None))
        return stock(module, store, importance)
    monkeypatch.setattr(P5, "bind", recording)
    assert run("lower", drafted_work, "--mode", "lut4-g32", "--calibration", stats, "--head-shards", "2") == 0
    assert set(weighted) == {("text", True), ("mtp", False)}
    index = json.loads((drafted_work / "lowered" / "coreml" / "functions.json").read_text())
    assert index["calibration"]["unweighted"] == ["mtp"]


def test_a_drafter_is_known_by_its_kind_in_the_spec():
    """The drafter's encodings follow from the spec's kind `draft`, not from a component's name: another decoder lowers
    in the stage's mode with its selectors."""
    from soliton.lower import stage

    assert stage.encoding_of("draft", "head", "exact", ("lm_head",)) == ("lut4-g32", (), 8)
    assert stage.encoding_of("draft", "extend", "fp16", ("lm_head",)) == ("fp16", (), 8)
    assert stage.encoding_of("decoder", "head", "exact", ("lm_head",)) == ("exact", ("lm_head",), 8)
    assert stage.encoding_of("decoder", "decode", "lut4-g32", (), 4) == ("lut4-g32", (), 8)


def test_an_encoder_s_bits_are_its_own():
    """The kind `encoder`: the stage's mode where that keeps the weights as they are, 8 bits where it compresses them,
    and the bits asked for in any mode; never the text's int8 selectors."""
    from soliton.lower import stage

    for mode in ("exact", "fp16"):
        assert stage.encoding_of("encoder", "encode", mode, ("lm_head",)) == (mode, (), 8)
    for mode in ("lut4-g8", "lut4-g32", "lut4-g16-pc", "int8-pc"):
        assert stage.encoding_of("encoder", "encode", mode, ("lm_head",)) == ("int8-pc", (), 8)
    for mode in ("exact", "lut4-g32", "lut4-g16-pc"):
        assert stage.encoding_of("encoder", "encode", mode, (), 8) == ("int8-pc", (), 8)
        assert stage.encoding_of("encoder", "encode", mode, (), 4) == ("lut4-g16-pc", (), 4)


def test_encoder_bits_need_an_encoder(drafted_work, tmp_path, capsys):
    from soliton.lower import stage

    work, _ = copy_of(drafted_work, tmp_path / "w")
    assert run("lower", work, "--backend", "none", "--encoder-bits", "4") == 1
    assert "holds no component of kind encoder" in capsys.readouterr().err
    with pytest.raises(ValueError, match="6 bits for an encoder's weights: Soliton has 8 and 4"):
        stage.lower(work, encoder_bits=6)


def test_a_workspace_with_another_component_needs_its_authored_spec(drafted_work, tmp_path, capsys):
    work = tmp_path / "copy"
    shutil.copytree(drafted_work / "traced", work / "traced")
    assert run("lower", work, "--backend", "none") == 1
    assert "authored/spec.json is missing: run soliton author (traced/ holds text, mtp)" in capsys.readouterr().err


def rebind(work, part="traced"):
    """Each module of the workspace's `part` (traced or lowered) recording the authored spec as it is now: a test's
    stand-in for tracing again, after it edits authored/spec.json by hand."""
    from soliton.lower import stage

    digest = stage.spec_digest(work)
    for path in (work / part).rglob("*.ir.json"):
        module = json.loads(path.read_text())
        module["metadata"]["trace"]["spec_sha256"] = digest
        path.write_text(json.dumps(module))


def copy_of(work, root):
    """A copy of a workspace's authored spec and traced modules, and the checkpoint it was authored from."""
    shutil.copytree(work / "authored", root / "authored")
    shutil.copytree(work / "traced", root / "traced")
    return root, pathlib.Path(json.loads((work / "authored" / "spec.json").read_text())["source"]["repo"])


def test_a_component_traced_before_it_was_authored_away_is_named(drafted_work, tmp_path, capsys):
    """Re-authored without its drafter, a workspace still holding traced/mtp/ is refused with the component named."""
    from soliton import authoring

    work, checkpoint = copy_of(drafted_work, tmp_path / "w")
    authoring.write_authored(checkpoint, work)
    assert run("lower", work, "--backend", "none") == 1
    err = capsys.readouterr().err
    assert "holds modules of component mtp, which" in err and "does not declare: re-run soliton trace" in err


def test_the_kind_not_the_name_makes_a_component_a_drafter(drafted_work, tmp_path, monkeypatch, capsys):
    """The same component authored as another kind (a decoder) lowers as the text does: its head in the stage's mode
    with the int8 selectors, and the back end weighs its tables by the statistics, which then need its weights."""
    from soliton.lower import stage

    work, _ = copy_of(drafted_work, tmp_path / "w")
    spec = json.loads((work / "authored" / "spec.json").read_text())
    spec["components"][1]["kind"] = "decoder"
    (work / "authored" / "spec.json").write_text(json.dumps(spec))
    assert run("lower", work, "--backend", "none", "--mode", "exact", "--int8", "lm_head", "--head-shards", "2") == 1
    assert "re-run soliton trace" in capsys.readouterr().err        # the traced modules are another spec's
    rebind(work)
    assert run("lower", work, "--backend", "none", "--mode", "exact", "--int8", "lm_head", "--head-shards", "2") == 0
    head = ir.loads((work / "lowered" / "mtp" / "head@S1.ir.json").read_text())
    assert {w.target_encoding for w in head.weights} == {"int8-pc"}
    stats = calibration_file(tmp_path / "stats.safetensors", drafted_work)       # the text's weights only
    monkeypatch.setattr(stage, "kinds_of", lambda work, components: {"text": "decoder", "mtp": "decoder"})
    capsys.readouterr()
    assert run("lower", drafted_work, "--mode", "lut4-g32", "--calibration", stats, "--head-shards", "2") == 1
    assert "the calibration statistics have no entry for mtp." in capsys.readouterr().err


def test_lower_refuses_modules_traced_from_another_authored_spec(tmp_path, capsys):
    """author, trace, change the checkpoint's config, author again: traced/ is the old spec's, and lower refuses it
    (it lowered it before, and the bundle's provenance then named a config its IR was not traced from). Traced again,
    it lowers, each lowered module keeping the spec's sha256 and whether its trace was replayed. Modules that record
    no spec (a workspace traced before they did) lower, with a warning."""
    from soliton.lower import stage

    (tmp_path / "tiny").mkdir()
    checkpoint = write_tiny(tmp_path / "tiny", mx.bfloat16)
    work = tmp_path / "w"
    shapes = ("--shape", "decode=1,128", "--shape", "head=1", "--no-check")
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, *shapes) == 0
    old = stage.spec_digest(work)
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"]["rms_norm_eps"] = 1e-5
    (checkpoint / "config.json").write_text(json.dumps(config))
    assert run("author", checkpoint, "-w", work) == 0
    assert stage.spec_digest(work) != old
    capsys.readouterr()
    assert run("lower", work, "--backend", "none") == 1
    err = capsys.readouterr().err
    assert f"was traced from the authored spec {old}" in err and "re-run soliton trace" in err
    assert not (work / "lowered").exists()
    assert run("trace", checkpoint, "-w", work, *shapes) == 0
    assert run("lower", work, "--backend", "none") == 0
    for path in (work / "lowered" / "text").glob("*.ir.json"):
        module = ir.loads(path.read_text())
        assert module.metadata["trace"]["spec_sha256"] == stage.spec_digest(work), path.name
        assert module.metadata["trace"]["replay"] == "skipped"
        jsonschema.validate(ir.to_dict(module), SCHEMA)
    for path in (work / "traced" / "text").glob("*.ir.json"):               # as a workspace traced before this
        module = json.loads(path.read_text())
        del module["metadata"]["trace"]["spec_sha256"], module["metadata"]["trace"]["replay"]
        path.write_text(json.dumps(module))
    capsys.readouterr()
    assert run("lower", work, "--backend", "none") == 0
    assert "do not record the authored spec they were traced from" in capsys.readouterr().out
