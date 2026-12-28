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


def test_a_state_another_component_holds_names_it_and_is_only_read():
    """The caches a drafter borrows (`State.owner`): written as the document says, and no result may write one."""
    module = ir.loads(next(p for p in VALID if p.stem == "traced-shared-kv-block").read_text())
    for s in module.states:
        s.owner = "text"
    document = ir.to_dict(module)
    jsonschema.validate(document, SCHEMA)
    assert {s["owner"] for s in document["states"]} == {"text"}
    assert ir.to_dict(ir.from_dict(document)) == document and ir.verify(module) == []
    f = module.functions[0]
    f.results.append(ir.Port(f.args[0].value, "kv_k", module.states[0].name))
    assert f"function {f.name}: writes state {module.states[0].name}, which component text holds" in ir.verify(module)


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
    (lambda m, f: (f.values.append(ir.Value("pos", (1,), "int32")), f.args.append(ir.Port("pos", "position"))),
     "argument position (pos) is int32 of rank 1 on the Neural Engine"),
    (lambda m, f: (f.values.append(ir.Value("pos", (1,), "int32")), f.args.append(ir.Port("pos", "position")),
                   f.results.append(ir.Port("pos", "position_out"))),
     "result position_out (pos) is int32 of rank 1 on the Neural Engine"),
    (lambda m, f: (f.values.append(ir.Value("big", (1, 1, 1, 1, 1, 2), "fp16")), f.args.append(ir.Port("big", "big"))),
     "argument big (big) is fp16 of rank 6 on the Neural Engine"),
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


def test_an_affine_weight_is_read_with_its_stored_settings():
    """The traced linear block reads its 4-bit, group-64 projection as such; read as 8-bit, it is refused."""
    module = blocks.linear_block()
    assert ir.verify(module) == []
    op = next(op for op in module.functions[0].ops if op.kind == "mlx.QuantizedMatmul")
    op.attrs["bits"] = 8
    assert any("reads w1 as 8-bit, group 64; it is stored 4-bit, group 64" in p for p in ir.verify(module)), \
        ir.verify(module)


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


def lowered(values, ops, args, results, weights=(), states=(), ports=None):
    """A lowered function with every op on the Neural Engine."""
    f = ir.Function("main", "decode", [ir.Port(a) for a in args], [ir.Port(r) for r in results], [], values, ops,
                    regions=[ir.Region("ne", [op.id for op in ops])])
    if ports:
        f.args, f.results, f.states = ports(f)
    return ir.Module("lowered", METADATA, [f], list(weights), list(states))


V = ir.Value
X = V("x", (1, 8, 1, 4), "fp16", "bc1s")
Y = V("y", (1, 16, 1, 4), "fp16", "bc1s")
W_INT4 = ir.WeightRef("w0", "lm_head.weight", (16, 1), {"kind": "affine", "bits": 4, "group_size": 32}, "int4-pc", HASH)


def test_a_transpose_in_a_region_is_a_recorded_exception_or_a_problem():
    """The transpose census: grouped-query attention's head move, made by P7, stays with its reason; the same move from
    no recorded pass, a pair of moves that cancel (a reshape between them or not), and a plain BC1S transpose are
    problems."""
    by_p7 = {"params": [], "passes": ["P2", "P7"]}
    heads, moved = V("x", (2, 2, 64, 1), "fp16", "bc1s_heads"), V("y", (2, 64, 2, 1), "fp16", "bc1s_heads")
    recorded = lowered([heads, moved], [ir.Op("op0", "ne.transpose", ["x"], ["y"], {"perm": [0, 2, 1, 3]}, by_p7)],
                       ["x"], ["y"])
    assert ir.verify(recorded) == []
    assert ir.transposes(recorded) == [("main", "op0", ir.TRANSPOSES["bc1s_heads", (0, 2, 1, 3)][1])]
    unmade = lowered([heads, moved], [ir.Op("op0", "ne.transpose", ["x"], ["y"], {"perm": [0, 2, 1, 3]})], ["x"], ["y"])
    pair = lowered([heads, moved, V("z", (2, 2, 64, 1), "fp16", "bc1s_heads")],
                   [ir.Op("op0", "ne.transpose", ["x"], ["y"], {"perm": [0, 2, 1, 3]}, by_p7),
                    ir.Op("op1", "ne.transpose", ["y"], ["z"], {"perm": [0, 2, 1, 3]}, by_p7)], ["x"], ["z"])
    viewed = lowered([heads, moved, V("v", (2, 64, 2, 1), "fp16", "bc1s_heads"),
                      V("z", (2, 2, 64, 1), "fp16", "bc1s_heads")],
                     [ir.Op("op0", "ne.transpose", ["x"], ["y"], {"perm": [0, 2, 1, 3]}, by_p7),
                      ir.Op("op1", "ne.reshape", ["y"], ["v"], {"shape": [2, 64, 2, 1]}),
                      ir.Op("op2", "ne.transpose", ["v"], ["z"], {"perm": [0, 2, 1, 3]}, by_p7)], ["x"], ["z"])
    plain = lowered([X, V("y", (1, 4, 1, 8), "fp16", "bc1s")],
                    [ir.Op("op0", "ne.transpose", ["x"], ["y"], {"perm": [0, 3, 2, 1]}, by_p7)], ["x"], ["y"])
    for module, refused in ((unmade, ["op0"]), (pair, ["op1"]), (viewed, ["op2"]), (plain, ["op0"])):
        problems = [p for p in ir.verify(module) if "the transpose census does not record as an exception" in p]
        assert [p.split("op ")[1].split(" ")[0] for p in problems] == refused, problems
        assert [op for _, op, reason in ir.transposes(module) if reason is None] == refused


def test_a_compressed_constant_feeds_its_conv_directly():
    direct = lowered([X, V("wq", (16, 8, 1, 1), "uint4", const={"weight": "w0"}), Y],
                     [ir.Op("op0", "ne.conv1x1", ["x", "wq"], ["y"])], ["x"], ["y"], [W_INT4])
    assert ir.verify(direct) == []
    dequantized = lowered([X, V("wq", (16, 8, 1, 1), "uint4", const={"weight": "w0"}),
                           V("s", (16, 1, 1, 1), "fp16", const={"inline": [[[[0.5]]]] * 16}),
                           V("wd", (16, 8, 1, 1), "fp16"), Y],
                          [ir.Op("op0", "ne.mul", ["wq", "s"], ["wd"]), ir.Op("op1", "ne.conv1x1", ["x", "wd"], ["y"])],
                          ["x"], ["y"], [W_INT4])
    assert any("reads compressed constant wq (uint4): it must feed a conv's weight directly" in p
               for p in ir.verify(dequantized))


@pytest.mark.parametrize("values, op, expected", [
    ([V("a", (1, 8, 1, 4), "int16"), V("b", (1, 8, 1, 4), "int16"), V("c", (1, 8, 1, 4), "int16")],
     ir.Op("op0", "ne.add", ["a", "b"], ["c"]), "value a of op op0 is int16 on the Neural Engine"),
    ([V("a", (1, 2, 3, 4, 8), "fp16"), V("b", (1, 2, 1, 8, 5), "fp16"), V("c", (1, 2, 3, 4, 5), "fp16")],
     ir.Op("op0", "ne.einsum", ["a", "b"], ["c"], {"equation": "abcde,abxef->abcdf"}), "matmuls are rank 4"),
    ([V("a", (1, 2, 3, 4, 8), "fp16"), V("b", (1, 2, 1, 8, 5), "fp16"), V("c", (1, 2, 3, 4, 5), "fp16")],
     ir.Op("op0", "mlx.Matmul", ["a", "b"], ["c"]), "is in an ne region, where only ne.* ops run"),
    ([X, V("k", (1,), "fp16", const={"inline": [1e5]}), V("c", (1, 8, 1, 4), "fp16")],
     ir.Op("op0", "ne.add", ["x", "k"], ["c"]), "beyond fp16's range"),
    ([X, V("k", (1,), "fp32", const={"inline": [-1e9]}), V("c", (1, 8, 1, 4), "fp16")],
     ir.Op("op0", "ne.add", ["x", "k"], ["c"]), "beyond fp16's range"),
    ([X, V("k", (1,), "bool", const={"inline": [True]}), V("c", (1, 8, 1, 4), "fp16")],
     ir.Op("op0", "ne.mul", ["x", "k"], ["c"]), "constant k is bool on the Neural Engine"),
])
def test_neural_engine_values_and_constants(values, op, expected):
    module = lowered(values, [op], [v.id for v in values if v.const is None and v.id not in op.results], op.results)
    assert any(expected in p for p in ir.verify(module)), ir.verify(module)


def test_states_follow_the_rules_of_their_kind():
    module = ir.Module("traced", METADATA, [], [], [ir.StateDecl("kv_k[0]", "kv", (1, 2, "T", 4), "fp16", "fixed",
                                                                 "overwrite"),
                                               ir.StateDecl("conv[0]", "conv", (1, 3, 8), "fp16", "bucketed",
                                                            "positional")])
    found = ir.verify(module)
    assert any("state kv_k[0]: a kv state is bucketed with positional updates" in p for p in found)
    assert any("state conv[0]: a conv state is fixed with overwrite updates" in p for p in found)


def stateful(variant="sound"):
    """A lowered recurrent step on the Neural Engine: s' = s * k + x, y = s' * k. Variants break EXP-0012's rules: the
    next state feeds nothing but its state write ("unread") or only a reduction nobody uses ("dead"), or a second read
    of the old state does not lead to the next one ("stray")."""
    s, s2 = V("s", (1, 8, 1, 4), "fp16", "bc1s"), V("s2", (1, 8, 1, 4), "fp16", "bc1s")
    t, r = V("t", (1, 8, 1, 4), "fp16", "bc1s"), V("r", (1, 1, 1, 4), "fp16", "bc1s")
    k = V("k", (1,), "fp16", const={"inline": [0.5]})
    ops = [ir.Op("op0", "ne.mul", ["s", "k"], ["t"]), ir.Op("op1", "ne.add", ["t", "x"], ["s2"])]
    ops.append(ir.Op("op2", "ne.mul", [{"sound": "s2", "unread": "t", "dead": "t", "stray": "s"}[variant], "k"],
                     ["y"]))
    if variant == "dead":
        ops.append(ir.Op("op3", "ne.reduce_sum", ["s2"], ["r"], {"axes": [1]}))
    values = [X, s, s2, t, r, k, V("y", (1, 8, 1, 4), "fp16", "bc1s")]

    def ports(f):
        return ([ir.Port("x"), ir.Port("s", "recurrent", "recurrent[0]")],
                [ir.Port("y"), ir.Port("s2", "recurrent_out", "recurrent[0]")], ["recurrent[0]"])
    state = ir.StateDecl("recurrent[0]", "recurrent", (1, 8, 1, 4), "fp16", "fixed", "overwrite")
    return lowered(values, ops, ["x", "s"], ["y", "s2"], states=[state], ports=ports)


def test_a_state_s_next_value_feeds_a_result_and_depends_on_every_read():
    assert ir.verify(stateful()) == []
    for variant in ("unread", "dead"):
        assert any("next value of state recurrent[0] (s2) feeds no result besides its state write" in p
                   for p in ir.verify(stateful(variant))), variant
    assert any("op op2 reads state recurrent[0] but the next value does not depend on it" in p
               for p in ir.verify(stateful("stray")))


def test_a_cache_the_host_writes_is_plain_io():
    """`readonly_io`: the Neural Engine reads the old cache, the host writes the next one; EXP-0012's rules are for
    states the Neural Engine writes."""
    cache, nxt = V("cache", (1, 8, 1, 6), "fp16", "bc1s"), V("nxt", (1, 8, 1, 6), "fp16", "bc1s")
    new, keys = V("new", (1, 8, 1, 1), "fp16", "bc1s"), V("keys", (1, 8, 1, 7), "fp16", "bc1s")
    pos = V("pos", (), "int32")
    f = ir.Function("main", "decode", [ir.Port("cache", "kv_k", "kv_k[0]"), ir.Port("new"), ir.Port("pos")],
                    [ir.Port("keys"), ir.Port("nxt", "kv_k_out", "kv_k[0]")], ["kv_k[0]"], [cache, nxt, new, keys, pos],
                    [ir.Op("op0", "ne.concat", ["cache", "new"], ["keys"], {"axis": 3}),
                     ir.Op("op1", "host.kv_store", ["cache", "new", "pos"], ["nxt"])],
                    regions=[ir.Region("ne", ["op0"]), ir.Region("host", ["op1"], "readonly_io: the host writes K/V")])
    state = ir.StateDecl("kv_k[0]", "kv", (1, 8, 1, 6), "fp16", "bucketed", "positional")
    assert ir.verify(ir.Module("lowered", METADATA, [f], [], [state])) == []


def test_ragged_inline_data_is_a_problem_not_a_crash():
    module = sound()
    module.functions[0].values[2].const = {"inline": [[1.0, 2.0], [3.0]]}
    found = ir.verify(module)
    assert any("constant c holds ragged data" in p for p in found)


def test_template_slots_stand_for_the_constants_of_their_function():
    module = blocks.linear_block()
    t = module.templates[0]
    t.weight_slots = ["norm"]
    t.instances = [ir.Instance("layer0", {"norm": "w0"}), ir.Instance("layer1", {"norm": "w3"})]
    found = ir.verify(module)
    assert any("constant v4 of block_linear is bound to weight w1, which no slot of the first instance layer0 binds"
               in p for p in found)
    assert any("instance layer1 binds slot norm to w3 [4]" in p and "the slot holds [64]" in p for p in found)
    module.weights.append(ir.WeightRef("w9", "model.layers.0.extra", (4,), {"kind": "bf16"}, None, HASH))
    t.weight_slots, t.instances = ["norm", "spare"], [ir.Instance("layer0", {"norm": "w0", "spare": "w9"})]
    assert any("slots ['spare'] stand for no weight constant" in p for p in ir.verify(module))


def test_every_instance_binds_a_slot_in_its_encoding():
    """A template function's constants are declared in its first instance's encodings, so an instance whose weight in
    a slot is encoded otherwise (an int8-pc override that chose one layer's weight alone, say) is a problem."""
    module = blocks.linear_block()
    t = module.templates[0]
    copies = [ir.WeightRef(f"{w.id}.1", w.path.replace("layers.0", "layers.1"), w.shape, w.source_format, "fp16",
                           w.content_hash) for w in module.weights]
    for w in module.weights:
        w.target_encoding = "fp16"
    module.weights += copies
    t.instances.append(ir.Instance("layer1", {slot: f"{w}.1" for slot, w in t.instances[0].bindings.items()}))
    assert ir.verify(module) == []
    norm = t.instances[1].bindings["norm"]
    next(w for w in copies if w.id == norm).target_encoding = "int8-pc"
    assert any(f"instance layer1 binds slot norm to {norm}, encoded int8-pc; the slot is encoded fp16" in p
               for p in ir.verify(module)), ir.verify(module)


def test_a_rule_that_cannot_read_an_op_is_a_problem_not_a_crash():
    module = sound()
    module.functions[0].ops[0] = ir.Op("op0", "ne.transpose", ["x"], ["y"], {"perm": ["a", "b"]})
    assert any("op op0 (ne.transpose): its operands do not fit the op (TypeError" in p for p in ir.verify(module))


def test_inline_data_matches_its_declared_shape():
    module = sound()
    module.functions[0].values[2].const = {"inline": [0.5, 0.25]}
    assert any("constant c holds data of shape [2], declared [1]" in p for p in ir.verify(module))
