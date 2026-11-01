"""soliton.ir: the data model, the `soliton-ir` v1 serializer and the verifier."""
import copy
import json
import pathlib

import blocks
import jsonschema
import pytest

from soliton import ir

SCHEMAS = pathlib.Path(__file__).resolve().parents[2] / "schemas"
VALID = sorted((SCHEMAS / "fixtures" / "valid" / "soliton-ir").glob("*.json"))
SCHEMA = json.loads((SCHEMAS / "soliton-ir.v1.schema.json").read_text())
METADATA = {"family": "qwen3_5", "model_package": "qwen3_5", "mlx": "0.32.4", "mlx_lm": "0.32.2",
            "source": {"repo": "tests/fixtures/tiny", "revision": None}, "device_profile": None}
HASH = "sha256:" + "0" * 64


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_fixtures_round_trip_and_verify(path):
    document = json.loads(path.read_text())
    module = ir.loads(path.read_text())
    assert ir.to_dict(module) == document
    jsonschema.validate(ir.to_dict(module), SCHEMA)
    assert ir.verify(module) == []


def test_a_document_of_another_format_is_refused():
    with pytest.raises(ir.FormatError):
        ir.from_dict({"format": "soliton-ir", "format_version": 2})


def sound():
    """y = x * w + c on the Neural Engine, fp16 throughout."""
    f = ir.Function(name="main", entry="decode", args=[ir.Port("x", "hidden")], results=[ir.Port("z", "hidden")],
                    values=[ir.Value("x", (1, 8, 1, 1), "fp16", "bc1s"), ir.Value("w", (1, 8, 1, 1), "fp16", "bc1s",
                                                                                     const={"weight": "w0"}),
                            ir.Value("c", (1,), "fp16", const={"inline": [0.5]}),
                            ir.Value("y", (1, 8, 1, 1), "fp16", "bc1s"), ir.Value("z", (1, 8, 1, 1), "fp16", "bc1s")],
                    ops=[ir.Op("op0", "ne.mul", ["x", "w"], ["y"]), ir.Op("op1", "ne.add", ["y", "c"], ["z"])],
                    regions=[ir.Region("ne", ["op0", "op1"])])
    return ir.Module(stage="lowered", metadata=METADATA, functions=[f],
                     weights=[ir.WeightRef("w0", "model.w", (8,), {"kind": "fp16"}, "fp16", HASH)])


def problems(change):
    module = sound()
    change(module, module.functions[0])
    jsonschema.validate(ir.to_dict(module), SCHEMA)       # every case is schema-valid; only the verifier objects
    return ir.verify(module)


def test_the_sound_module_verifies():
    assert ir.verify(sound()) == []
    assert ir.check(sound()) is not None


def test_check_raises_with_every_problem():
    module = sound()
    module.functions[0].ops.reverse()
    with pytest.raises(ir.VerifyError) as err:
        ir.check(module)
    assert any("before it is defined" in p for p in err.value.problems)


@pytest.mark.parametrize("change, expected", [
    (lambda m, f: f.ops.reverse(), "reads y before it is defined"),
    (lambda m, f: f.ops.append(ir.Op("op2", "ne.add", ["x", "x"], ["y"])), "defines y, which is already defined"),
    (lambda m, f: f.values.append(copy.deepcopy(f.values[0])), "value x is declared twice"),
    (lambda m, f: setattr(f.values[1], "const", {"weight": "w9"}), "bound to unknown weight w9"),
    (lambda m, f: setattr(f, "results", [ir.Port("q")]), "result q is never defined"),
    (lambda m, f: setattr(f, "states", ["kv[0]"]), "undeclared state kv[0]"),
    (lambda m, f: f.ops[1].__setattr__("operands", ["y", "nope"]), "reads undeclared value nope"),
    (lambda m, f: setattr(f.ops[0], "composite", {"reference": "ref", "version": 1}), "names no reference function"),
])
def test_structural_problems(change, expected):
    assert any(expected in p for p in problems(change)), problems(change)


@pytest.mark.parametrize("change, expected", [
    (lambda m, f: f.regions[0].ops.pop(), "op op1 is in no region"),
    (lambda m, f: f.regions.append(ir.Region("ne", ["op1"])), "op op1 is in more than one region"),
    (lambda m, f: setattr(f.values[3], "dtype", "fp32"), "value y of op op0 is fp32 on the Neural Engine"),
    (lambda m, f: setattr(f.values[3], "shape", (1, 1, 1, 1, 2, 4)), "has rank 6 on the Neural Engine"),
    (lambda m, f: setattr(f.ops[1], "kind", "mlx.DynamicSliceUpdate"), "writes at a run-time index"),
    (lambda m, f: setattr(f.values[2], "const", {"inline": [1e-6]}), "below fp16's smallest normal"),
])
def test_neural_engine_region_problems(change, expected):
    assert any(expected in p for p in problems(change)), problems(change)


def test_a_cpu_region_needs_its_declaration():
    module = sound()
    module.functions[0].regions = [ir.Region("ne", ["op0"]), ir.Region("cpu", ["op1"])]
    with pytest.raises(jsonschema.ValidationError):              # the format refuses it, and so does the verifier
        jsonschema.validate(ir.to_dict(module), SCHEMA)
    assert any("cpu region without the declaration" in p for p in ir.verify(module))


def test_a_cpu_region_with_its_declaration_is_sound():
    def change(m, f):
        f.ops[1] = ir.Op("op1", "mlx.AsType", ["y"], ["z"], {"dtype": "fp32"})
        f.regions = [ir.Region("ne", ["op0"]), ir.Region("cpu", ["op1"], "the cast stays on the host in this test")]
        f.values[4].dtype = "fp32"
    assert problems(change) == []


def test_large_constants_may_hold_small_values():
    def change(m, f):
        f.values[2].shape = (128,)
        f.values[2].const = {"inline": [1e-6] * 128}
        f.values[4].shape = (1, 8, 1, 128)
    assert problems(change) == []


@pytest.mark.parametrize("change, expected", [
    (lambda m, f: setattr(f.values[3], "shape", (1, 8, 1, 2)), "op op0 (ne.mul) gives y as fp16 [1, 8, 1, 1], "
                                                                "declared fp16 [1, 8, 1, 2]"),
    (lambda m, f: setattr(f.values[1], "shape", (1, 7, 1, 1)), "op op0 (ne.mul): shapes"),
    (lambda m, f: setattr(f.ops[0], "kind", "ne.frobnicate"), "ne.frobnicate has no type rule"),
    (lambda m, f: setattr(f.ops[0], "kind", "ne.reshape"), "takes 1 operands, not 2"),
    (lambda m, f: f.ops.__setitem__(0, ir.Op("op0", "ne.softmax", ["x"], ["y"])), "lacks attr 'axis'"),
])
def test_type_rule_problems(change, expected):
    assert any(expected in p for p in problems(change)), problems(change)


def test_a_composite_must_match_its_reference_function():
    module = blocks.linear_block()
    module.function("gated_delta_reference").args[5], module.function("gated_delta_reference").args[6] = (
        module.function("gated_delta_reference").args[6], module.function("gated_delta_reference").args[5])
    assert ir.verify(module) == []                      # A_log and dt_bias have the same type: not detectable
    module.function("gated_delta_reference").values[5].dtype = "fp32"
    assert any("differ from reference function gated_delta_reference" in p for p in ir.verify(module))


def test_ports_carry_declared_states_of_their_shape():
    module = blocks.linear_block()
    block = module.function("block_linear")
    block.args[1].state = "conv[9]"
    block.results[1].state = "recurrent[0]"
    found = ir.verify(module)
    assert any("carries state conv[9], which the function does not list" in p for p in found)
    assert any("has shape [1, 3, 96], state recurrent[0] [1, 4, 16, 16]" in p for p in found)


def test_template_bindings_match_the_slots():
    module = sound()
    module.templates.append(ir.Template("blk", HASH, "main", ["w"], [ir.Instance("layer0", {"w": "w0"}),
                                                                      ir.Instance("layer1", {"v": "w0"}),
                                                                      ir.Instance("layer2", {"w": "w7"})]))
    found = ir.verify(module)
    assert any("instance layer1 binds ['v'] instead of the slots ['w']" in p for p in found)
    assert any("instance layer2 binds slot w to unknown weight w7" in p for p in found)
    assert not any("layer0" in p for p in found)
