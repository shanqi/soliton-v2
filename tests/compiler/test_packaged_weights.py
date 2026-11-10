"""cli.packaged_weights on the tiny checkpoint: a lowered workspace's weights bound for the interpreter exactly as its
packages hold them. A palettized weight's tables depend on the calibration statistics the workspace was lowered with,
which only lowered/coreml/functions.json records: bound without them (P5.bind alone) they are other tables, as
EXP-0062's interpreter bound the 27B's (EXP-0064). So the helper takes the recorded file, held to its sha256, and
refuses to fit such a weight without it. Core ML runs nothing here: the packages' tables are read from their MIL
programs."""
import argparse
import hashlib
import json
import shutil

import coremltools as ct
import mlx.core as mx
import numpy as np
import pytest
from coremltools.converters.mil.frontend.milproto.load import load as load_program
from safetensors.numpy import save_file

from soliton import cli, ir
from soliton.backends.coreml.build import needed
from soliton.ir import views
from soliton.lower import weights as P5
from soliton.models.qwen3_5.tests.configs import write_tiny

DECODE, HEAD = "decode@S1,T128.ir.json", "head@S1.ir.json"


def run(*argv):
    parser = argparse.ArgumentParser(prog="soliton")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.add_author(subparsers)
    cli.add_trace(subparsers)
    cli.add_lower(subparsers)
    args = parser.parse_args([str(a) for a in argv])
    return args.handler(args)


def calibration_file(path, work, seed):
    """A soliton-calibration file of random mean squares (from `seed`) for every projection the workspace's traced
    modules hold."""
    widths = {}
    for module in (ir.loads(p.read_text()) for p in (work / "traced" / "text").glob("*.ir.json")):
        for w in module.weights:
            if w.source_format["kind"] == "affine":
                widths[w.path] = w.shape[1] * 32 // w.source_format["bits"]
    rng = np.random.default_rng(seed)
    save_file({p: rng.uniform(0, 4, n).astype(np.float32) ** 2 for p, n in sorted(widths.items())}, path,
              metadata={"format": "soliton-calibration", "format_version": "1", "statistic": "mean_square",
                        "dataset": "random"})
    return path


def sha256(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    """The tiny model at 8 layers (two periods of its schedule, so two segment instances), traced unchecked."""
    checkpoint = write_tiny(tmp_path_factory.mktemp("tiny"), mx.bfloat16, num_hidden_layers=8,
                            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2)
    work = tmp_path_factory.mktemp("traced") / "w"
    assert run("author", checkpoint, "-w", work) == 0
    assert run("trace", checkpoint, "-w", work, "--shape", "decode=1,128", "--shape", "prefill=64,128",
               "--shape", "head=1", "--no-check") == 0
    return work


def lowered(traced, root, *argv):
    """A copy of the traced workspace at `root`, lowered lut4-g32 with the head in two shards and `argv`."""
    shutil.copytree(traced / "authored", root / "authored")
    shutil.copytree(traced / "traced", root / "traced")
    assert run("lower", root, "--mode", "lut4-g32", "--head-shards", "2", *argv) == 0
    return root


@pytest.fixture(scope="module")
def calibrated(traced, tmp_path_factory):
    """(the workspace lowered with a calibration file and the head int8-pc (the mixed build), the file)."""
    root = tmp_path_factory.mktemp("calibrated")
    stats = calibration_file(root / "stats.safetensors", traced, seed=0)
    return lowered(traced, root / "w", "--calibration", stats, "--int8", "lm_head"), stats


@pytest.fixture(scope="module")
def uncalibrated(traced, tmp_path_factory):
    """(the workspace lowered without statistics, its head palettized too, None)."""
    return lowered(traced, tmp_path_factory.mktemp("uncalibrated") / "w"), None


def module(work, name):
    return ir.loads((work / "lowered" / "text" / name).read_text())


def package_functions(work):
    """[(package path, function name, lowered module, IR function, instance)] for every function of every package."""
    index = json.loads((work / "lowered" / "coreml" / "functions.json").read_text())
    modules, found = {}, []
    for _, info in sorted(index["packages"].items()):
        for name, d in info["functions"].items():
            if d["module"] not in modules:
                modules[d["module"]] = module(work, d["module"])
            found.append((work / "lowered" / "coreml" / info["package"], name, modules[d["module"]], d["function"],
                          d["instance"]))
    return found


def digest(indices, tables):
    """A palettized constant's (O, …) indices and its tables, one per group of rows, as a digest of the indices (uint8)
    and of each row's table (fp16): 32-row tables written as 16-row pairs (EXP-0040) digest alike."""
    indices = np.asarray(indices, np.uint8)
    tables = np.asarray(tables, np.float16).reshape(-1, 16)
    rows = np.repeat(tables, indices.shape[0] // tables.shape[0], axis=0)
    return hashlib.sha256(indices.reshape(indices.shape[0], -1).tobytes() + rows.tobytes()).hexdigest()


def packaged_tables(package, function):
    """The digests of every constexpr_lut_to_dense in one function of a package: its tables as Core ML holds them."""
    spec = ct.utils.load_spec(str(package))
    program = load_program(spec, spec.specificationVersion, str(package / "Data" / "com.apple.CoreML" / "weights"))
    return sorted(digest(op.indices.val, op.lut.val) for op in program.functions[function].operations
                  if op.op_type == "constexpr_lut_to_dense")


def parts(data):
    """A bound weight's arrays: a palettized one's indices and tables, a scaled one's codes and scales, an affine one's
    codes, scales and biases, or the array itself."""
    if isinstance(data, views.Palettized):
        return data.indices, data.tables
    if isinstance(data, views.Scaled):
        return data.codes, data.scales
    return tuple(data) if isinstance(data, tuple) else (data,)


def bound_tables(module, function, instance, weights):
    """The digests of the palettized constants that `function` reads as `instance`, from bound weights."""
    rebind = module.rebinding(function, instance) if instance is not None else {}
    return sorted(digest(*views.palettized(v, weights[rebind.get(v.weight, v.weight)]))
                  for v in module.function(function).values if v.weight is not None and v.dtype == "uint4")


@pytest.mark.parametrize("case", ["calibrated", "uncalibrated"])
def test_each_function_binds_to_its_packaged_tables_bit_for_bit(case, request):
    """Every function of every package (both entry points of each segment's, each head shard), bound through the helper
    with the file the workspace was lowered with (none without one), holds the indices and tables its package holds,
    bit for bit, and only the weights it reads. Bound by P5.bind alone, a calibrated workspace's tables are others,
    every one of them: the hazard the helper closes."""
    work, stats = request.getfixturevalue(case)
    store, checked = cli.weight_store(work), {}
    for package, name, lowered_module, function, instance in package_functions(work):
        weights = cli.packaged_weights(work, lowered_module, function, instance, stats)
        assert set(weights) == needed(lowered_module, function, instance), (package.stem, name)
        held = packaged_tables(package, name)
        assert bound_tables(lowered_module, function, instance, weights) == held, (package.stem, name)
        plain = set(bound_tables(lowered_module, function, instance, P5.bind(lowered_module, store)))
        assert plain.isdisjoint(held) if stats is not None else plain == set(held), (package.stem, name)
        checked[package.stem, name] = len(held)
    head = 0 if case == "calibrated" else 1                             # the calibrated build's head is int8-pc
    assert sorted(checked) == [("head_00", "head"), ("head_01", "head"), ("sb00", "decode_t128"),
                               ("sb00", "prefill_t128"), ("sb01", "decode_t128"), ("sb01", "prefill_t128")]
    assert checked["head_00", "head"] == checked["head_01", "head"] == head
    assert len({n for (package, _), n in checked.items() if package.startswith("sb")}) == 1
    assert checked["sb00", "decode_t128"] >= 10


def test_without_the_recorded_file_a_palettized_weight_is_refused(calibrated):
    """The record names statistics: a function reading palettized weights they weigh is refused without the file,
    and the refusal names the file and its digest; a head shard, which reads no tables (its projection is int8-pc, its
    norm fp16), needs no statistics and binds without them as with them."""
    work, stats = calibrated
    with pytest.raises(ValueError, match="whose packaged tables were fit with the calibration statistics") as e:
        cli.packaged_weights(work, module(work, DECODE), "segment", "segment0")
    assert f"stats.safetensors ({sha256(stats)})" in str(e.value)
    head = module(work, HEAD)
    alone, held = (cli.packaged_weights(work, head, "head_shard_1", None, f) for f in (None, stats))
    assert list(alone) == list(held) and [type(d) for d in alone.values()].count(views.Scaled) == 1
    for k, d in alone.items():
        assert all(np.array_equal(a, b) for a, b in zip(parts(d), parts(held[k]), strict=True)), k


def test_another_calibration_file_is_refused(calibrated, tmp_path):
    """The file is held to the record's sha256, not its name: other statistics under the same name are refused, the
    refusal naming the file the packages were fit with, and so is a file that is no calibration file."""
    work, stats = calibrated
    decode = module(work, DECODE)
    other = calibration_file(tmp_path / "stats.safetensors", work, seed=1)
    with pytest.raises(ValueError, match="is not the calibration file the packages' tables were fit with") as e:
        cli.packaged_weights(work, decode, "segment", "segment0", other)
    assert f"stats.safetensors ({sha256(stats)})" in str(e.value) and sha256(other) in str(e.value)
    head = module(work, HEAD)
    with pytest.raises(ValueError, match="is not the calibration file"):        # whether or not the function needs it
        cli.packaged_weights(work, head, "head_shard_0", None, other)
    (tmp_path / "junk.safetensors").write_bytes(b"not a file")
    with pytest.raises(ValueError, match="not a calibration file"):
        cli.packaged_weights(work, decode, "segment", "segment0", tmp_path / "junk.safetensors")


def test_a_file_is_refused_where_the_record_names_none(uncalibrated, calibrated):
    """Lowered without statistics, the packages' tables weigh every value alike: binding with a file would fit
    others."""
    work, _ = uncalibrated
    with pytest.raises(ValueError, match="records no calibration statistics"):
        cli.packaged_weights(work, module(work, DECODE), "segment", "segment0", calibrated[1])


def test_a_function_that_no_package_runs_is_refused(calibrated, tmp_path):
    """The step program, an instance the module does not have and a template function without its instance are
    refused, as is a workspace lowered without its back end (no functions.json, so no packaged tables)."""
    work, stats = calibrated
    decode = module(work, DECODE)
    for function, instance in [("decode", None), ("segment", "segment7"), ("segment", None)]:
        with pytest.raises(ValueError, match=f"no package in .* runs {function} as {instance} for decode_t128"):
            cli.packaged_weights(work, decode, function, instance, stats)
    bare = tmp_path / "w"
    for part in ("authored", "traced", "lowered/text"):
        shutil.copytree(work / part, bare / part)
    with pytest.raises(FileNotFoundError, match="functions.json is missing"):
        cli.packaged_weights(bare, decode, "segment", "segment0", stats)
