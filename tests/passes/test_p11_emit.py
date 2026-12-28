"""P11 `emit` for Core ML (step 1.5's check): every function a lowered step program calls, emitted in float32 with its
states as inputs and outputs and run by Core ML on the CPU only, equals the interpreter on the inputs the program gives
it. Nothing runs on the Neural Engine here."""
import numpy as np
import pytest
from coremltools.converters.mil.mil import types

from soliton import interp, ir, quant
from soliton.backends import coreml
from soliton.ir import views
from soliton.lower import stage
from soliton.lower import weights as P5


def store(traced, entry):
    return traced["store" + entry[entry.index("/"):] if "/" in entry else "store"]


def calls(module, weights, rng):
    """[(function, instance, {argument value id: array})] for each call of the module's step program, its operands as
    the program computes them from random hidden rows and states, position 5 and real rows that leave some padded: 13
    of a 16-row chunk, 5 of verify's 8."""
    program = module.functions[0]
    values = program.value_map()
    rows = next((values[p.value].shape[-1] for p in program.args if p.role == "hidden"), 16)
    fixed = {"position": np.array(5, np.int32), "lengths": np.array([13 if rows >= 16 else max(1, rows - 3)], np.int32)}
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


@pytest.mark.parametrize("mode", ["fp16", "exact", "lut4-g32", "lut4-g16-pc", "int8-pc"])
@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "decode/deep", "prefill/mixed", "head/mixed",
                                   "decode/gdn", "prefill/hd256", "prefill/bf16", "decode/hd256", "head/bf16",
                                   "prefill/deep", "decode/mixed", "mtp.extend", "mtp.draft", "mtp.head"])
def test_each_called_function_runs_on_the_cpu_as_the_interpreter_does(traced, entry, mode):
    """Within 1e-5 of each output's largest value (measured: at most 1.1e-6): Core ML's float32 CPU kernels sum in
    their own order."""
    runs_as_the_interpreter_does(traced, entry, mode)


@pytest.mark.parametrize("entry", ["head", "head/mixed", "head/bf16"])
def test_a_mixed_head_runs_on_the_cpu_as_the_interpreter_does(traced, entry):
    """lut4-g32 with the LM head int8-pc (its four shards cut anywhere), the 8-bit head of "…/mixed" among them.
    The head module's only projection is the head, so it lowers alike in every mode."""
    runs_as_the_interpreter_does(traced, entry, "lut4-g32", ("lm_head",))


def runs_as_the_interpreter_does(traced, entry, mode, int8=(), variant=None):
    module = stage.lower_module(traced[entry][0], mode, head_shards=4 if entry.startswith("head") else 1, int8=int8,
                                variant=variant)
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


def _function(values, ops, args, results, states=()):
    f = ir.Function("f", "block", args, results, [s.name for s in states], values, ops)
    return ir.Module("lowered", {}, [f], [], list(states))


def _run(module, inputs):
    model = coreml.convert(coreml.emit(module, "f", {}, precision="fp32", states="io"), "fp32")
    f = module.function("f")
    got = model.predict({n: inputs[p.value] for p, n in zip(f.args, coreml.names(f.args), strict=True)})
    return {p.value: got[n] for p, n in zip(f.results, coreml.output_names(f), strict=True)}


def test_a_matmul_by_a_value_made_of_constants_transposes_it_first():
    """y = sqrt(c), transposed by the matmul, at EXP-0031's shapes: Core ML's CPU computes a matmul by a constant with
    transpose_y wrong there (by 3e35 with the emitter's transpose undone), and MIL folds sqrt(c) into one."""
    c = np.abs(np.random.default_rng(3).standard_normal((1, 6, 16, 16))).astype(np.float32) + 0.1
    values = [ir.Value("x", (1, 6, 1, 16), "fp32", "bc1s"),
              ir.Value("c", c.shape, "fp32", const={"inline": c.tolist()}), ir.Value("y", c.shape, "fp32"),
              ir.Value("z", (1, 6, 1, 16), "fp32", "bc1s")]
    ops = [ir.Op("op0", "ne.sqrt", ["c"], ["y"]), ir.Op("op1", "ne.matmul", ["x", "y"], ["z"], {"transpose_y": True})]
    module = _function(values, ops, [ir.Port("x", "hidden")], [ir.Port("z", "hidden_out")])
    x = np.random.default_rng(4).standard_normal((1, 6, 1, 16)).astype(np.float32)
    np.testing.assert_allclose(_run(module, {"x": x})["z"], x @ np.swapaxes(np.sqrt(c), -1, -2), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("end, stride", [([1, 4, 1, 99], None), ([1, 4, 1, 8], [2, 1, 1, 1])])
def test_a_slice_of_the_whole_value_is_the_value_by_python_bounds(end, stride):
    """An end past the axis, or a stride over an axis of one, still takes the whole value (the IR's slices are
    Python's): the emitted program holds no slice_by_index (the converter's own passes would drop it later, but not
    before Core ML's CPU crashed on one)."""
    values = [ir.Value("x", (1, 4, 1, 8), "fp32", "bc1s"), ir.Value("y", (1, 4, 1, 8), "fp32", "bc1s"),
              ir.Value("z", (1, 4, 1, 8), "fp32", "bc1s")]
    attrs = {"begin": [0, 0, 0, 0], "end": end, **({"stride": stride} if stride else {})}
    ops = [ir.Op("op0", "ne.slice", ["x"], ["y"], attrs), ir.Op("op1", "ne.add", ["y", "x"], ["z"])]
    module = _function(values, ops, [ir.Port("x", "hidden")], [ir.Port("z", "hidden_out")])
    program = coreml.emit(module, "f", {}, precision="fp32", states="io")
    assert "slice_by_index" not in [op.op_type for op in program.functions["main"].operations]
    x = np.random.default_rng(6).standard_normal((1, 4, 1, 8)).astype(np.float32)
    np.testing.assert_allclose(_run(module, {"x": x})["z"], 2 * x, rtol=1e-6)


@pytest.mark.parametrize("rows", [16, 32, 64])
def test_a_palettized_kernel_computes_on_the_cpu_in_fp16_as_its_tables_say(rows):
    """Core ML's CPU computes an fp16 conv over tables of 32 rows wrong when S > 1 (EXP-0040: by its whole size, as
    here without the emitter's rewrite); written as twice as many tables of 16, it holds the same weights and is right.
    Other table sizes are written as they are."""
    rng = np.random.default_rng(7)
    data = views.Palettized(rng.integers(0, 16, (128, 64), dtype=np.uint8),
                            np.sort(rng.standard_normal((128 // rows, 16)), 1).astype(np.float16).astype(np.float32))
    values = [ir.Value("x", (1, 64, 1, 4), "fp16", "bc1s"),
              ir.Value("w", (128, 64, 1, 1), "uint4", "bc1s", const={"weight": "w"}),
              ir.Value("y", (1, 128, 1, 4), "fp16", "bc1s")]
    f = ir.Function("f", "block", [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")], [], values,
                    [ir.Op("op0", "ne.conv1x1", ["x", "w"], ["y"])])
    module = ir.Module("lowered", {}, [f], [ir.WeightRef("w", "w", (128, 64), {"kind": "fp32"}, f"lut4-g{rows}",
                                                         "sha256:" + "0" * 64)])
    program = coreml.emit(module, "f", {"w": data})
    lut = next(op for op in program.functions["main"].operations if op.op_type == "constexpr_lut_to_dense")
    assert lut.lut.shape[0] == 128 // (16 if rows == 32 else rows)
    x = rng.standard_normal((1, 64, 1, 4)).astype(np.float16)
    got = coreml.convert(program, "fp16").predict({"hidden": x})["hidden_out"]
    want = data.dense() @ x[0, :, 0, :].astype(np.float32)
    np.testing.assert_allclose(got[0, :, 0, :], want, rtol=0, atol=5e-3 * np.abs(want).max())


@pytest.mark.parametrize("zeros", [0, 0.2, 0.4, 1])
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_a_2_bit_kernel_computes_what_its_tables_say_with_its_zeros_left_out_or_not(zeros, precision):
    """2-bit indices into tables of 4, which hold zero at an index of their own: from coreml.ZEROS of zeros on, the
    program holds only the other places' indices; the outputs are the tables' either way, and a kernel of zeros alone
    is written whole."""
    rng = np.random.default_rng(int(zeros * 10))
    indices = np.where(rng.random((64, 48)) < zeros, 2, rng.choice([0, 1, 3], (64, 48))).astype(np.uint8)
    tables = np.array([[-1, -0.5, 0, 0.5], [-0.75, -0.25, 0, 0.25]] * 2, np.float32)
    data = views.Palettized(indices, tables)
    values = [ir.Value("x", (1, 48, 1, 4), "fp16", "bc1s"),
              ir.Value("w", (64, 48, 1, 1), "uint2", "bc1s", const={"weight": "w"}),
              ir.Value("y", (1, 64, 1, 4), "fp16", "bc1s")]
    f = ir.Function("f", "block", [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")], [], values,
                    [ir.Op("op0", "ne.conv1x1", ["x", "w"], ["y"])])
    module = ir.Module("lowered", {}, [f], [ir.WeightRef("w", "w", (64, 48), {"kind": "fp32"}, "lut2-g16-pc",
                                                         "sha256:" + "0" * 64)])
    program = coreml.emit(module, "f", {"w": data}, precision=precision)
    kinds = [op.op_type for op in program.functions["main"].operations if op.op_type.startswith("constexpr")]
    assert kinds == (["constexpr_lut_to_sparse", "constexpr_sparse_to_dense"] if zeros == 0.4 else
                     ["constexpr_lut_to_dense"])
    x = rng.standard_normal((1, 48, 1, 4)).astype(np.float16)
    got = coreml.convert(program, precision).predict({"hidden": x})["hidden_out"]
    want = data.dense() @ x[0, :, 0, :].astype(np.float32)
    np.testing.assert_allclose(got[0, :, 0, :], want, rtol=0, atol=5e-3 * max(np.abs(want).max(), 1e-6))


def test_a_lookup_of_entries_times_scales_is_refused():
    """A palettized weight with a scale per row has no single lookup: the emitter takes its `entries` view alone, so
    that no program can leave the scales out."""
    data = views.Palettized(np.zeros((64, 8), np.uint8), np.ones((4, 16), np.float32), np.ones(64, np.float32))
    for const, refused in (({"weight": "w"}, True), ({"weight": "w", "palette": "entries"}, False)):
        values = [ir.Value("x", (1, 8, 1, 1), "fp16", "bc1s"),
                  ir.Value("w", (64, 8, 1, 1), "uint4", "bc1s", const=const),
                  ir.Value("y", (1, 64, 1, 1), "fp16", "bc1s")]
        f = ir.Function("f", "block", [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")], [], values,
                        [ir.Op("op0", "ne.conv1x1", ["x", "w"], ["y"])])
        module = ir.Module("lowered", {}, [f], [ir.WeightRef("w", "w", (64, 8), {"kind": "fp32"}, "lut4-g16-pc",
                                                             "sha256:" + "0" * 64)])
        if refused:
            with pytest.raises(views.ViewError, match="times their rows' scales, which no lookup makes"):
                coreml.emit(module, "f", {"w": data})
        else:
            coreml.emit(module, "f", {"w": data})


@pytest.mark.parametrize("S", [1, 4, 64])
def test_a_scaled_kernel_computes_on_the_cpu_in_fp16_as_its_codes_and_scales_say(S):
    """int8 codes with a scale per row, as scale_rows() makes them from rows whose sizes span four decades, whole and
    as a shard of rows cut where no table would allow: one constexpr_blockwise_shift_scale each, with (O, 1, 1, 1)
    scales, which Core ML's CPU computes in fp16 within 5e-3 of each output's Σ|w·x| at every S (fp16's own error:
    measured at most 2.1e-3 at widths 64–5120 and S = 1–64, as over a dense fp16 kernel), with no fault like that of
    32-row tables. An output's own size is no measure at S = 1, where a dot product can cancel to nearly nothing."""
    rng = np.random.default_rng(8)
    w = (rng.standard_normal((128, 64)) * np.logspace(-3, 1, 128)[:, None]).astype(np.float32)
    data = views.Scaled(*quant.scale_rows(w))
    values = [ir.Value("x", (1, 64, 1, S), "fp16", "bc1s"),
              ir.Value("w", (128, 64, 1, 1), "int8", "bc1s", const={"weight": "w"}),
              ir.Value("y", (1, 128, 1, S), "fp16", "bc1s"),
              ir.Value("v", (77, 64, 1, 1), "int8", "bc1s", const={"weight": "w", "rows": [13, 90]}),
              ir.Value("z", (1, 77, 1, S), "fp16", "bc1s")]
    f = ir.Function("f", "block", [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out"), ir.Port("z", "rows")], [],
                    values, [ir.Op("op0", "ne.conv1x1", ["x", "w"], ["y"]),
                             ir.Op("op1", "ne.conv1x1", ["x", "v"], ["z"])])
    module = ir.Module("lowered", {}, [f], [ir.WeightRef("w", "w", (128, 64), {"kind": "fp32"}, "int8-pc",
                                                         "sha256:" + "0" * 64)])
    assert ir.verify(module) == []
    program = coreml.emit(module, "f", {"w": data})
    scaled = [op for op in program.functions["main"].operations if op.op_type == "constexpr_blockwise_shift_scale"]
    assert [(op.data.dtype, op.data.shape, op.scale.shape) for op in scaled] == [
        (types.int8, (128, 64, 1, 1), (128, 1, 1, 1)), (types.int8, (77, 64, 1, 1), (77, 1, 1, 1))]
    x = rng.standard_normal((1, 64, 1, S)).astype(np.float16)
    got = coreml.convert(program, "fp16").predict({"hidden": x})
    for name, rows in (("hidden_out", slice(0, 128)), ("rows", slice(13, 90))):
        dense, xs = data.dense()[rows], x[0, :, 0, :].astype(np.float32)
        error = np.abs(got[name][0, :, 0, :] - dense @ xs) / (np.abs(dense) @ np.abs(xs))
        assert error.max() <= 5e-3, (name, error.max())


def test_only_a_constant_with_no_exact_view_reads_scaled_codes():
    """An `exact` bias view the verifier takes in any dtype, int8 among them, is the dense kernel the interpreter reads,
    as before int8-pc (review): the emitter reads int8 as scaled codes only where the interpreter and verifier do."""
    rng = np.random.default_rng(9)
    codes = rng.integers(0, 2 ** 32, (8, 16), dtype=np.uint32)
    data = (codes, rng.uniform(0.01, 0.1, (8, 2)).astype(np.float32), rng.uniform(-1, 1, (8, 2)).astype(np.float32))
    values = [ir.Value("x", (1, 2, 1, 1), "fp32", "bc1s"),
              ir.Value("b", (8, 2, 1, 1), "int8", "bc1s", const={"weight": "w", "exact": "bias"}),
              ir.Value("y", (1, 8, 1, 1), "fp32", "bc1s")]
    module = ir.Module("lowered", {}, [ir.Function("f", "block", [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")],
                                                   [], values, [ir.Op("op0", "ne.conv1x1", ["x", "b"], ["y"])])],
                       [ir.WeightRef("w", "w", (8, 16), {"kind": "affine", "bits": 4, "group_size": 64}, "exact",
                                     "sha256:" + "0" * 64)])
    assert ir.verify(module) == []
    x = rng.standard_normal((1, 2, 1, 1)).astype(np.float32)
    want = interp.run(module, "f", {"x": x}, {"w": data})["y"]
    program = coreml.emit(module, "f", {"w": data}, precision="fp32", states="io")
    assert "constexpr_blockwise_shift_scale" not in [op.op_type for op in program.functions["main"].operations]
    got = coreml.convert(program, "fp32").predict({"hidden": x})["hidden_out"]
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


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


def test_a_reversed_slice_and_a_shape_the_ir_does_not_declare_are_refused():
    """Core ML reads a reversed slice's bounds otherwise than Python (one that runs to the front drops an element), and
    an op's emitted shape must be the one the IR declares."""
    values = [ir.Value("x", (1, 4, 1, 8), "fp32", "bc1s"), ir.Value("y", (1, 4, 1, 8), "fp32", "bc1s")]
    reversed_ = _function(values, [ir.Op("op0", "ne.slice", ["x"], ["y"], {"begin": [0, 0, 0, 7], "end": [1, 4, 1, -9],
                                                                         "stride": [1, 1, 1, -1]})],
                          [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")])
    with pytest.raises(coreml.EmitError, match="slices in reverse"):
        coreml.emit(reversed_, "f", {}, precision="fp32", states="io")
    narrow = ir.Value("y", (1, 4, 1, 4), "fp32", "bc1s")                  # x + x is (1, 4, 1, 8)
    wrong = _function([values[0], narrow], [ir.Op("op0", "ne.add", ["x", "x"], ["y"])], [ir.Port("x", "hidden")],
                      [ir.Port("y", "hidden_out")])
    with pytest.raises(coreml.EmitError, match=r"emits shape \(1, 4, 1, 8\), the IR declares \(1, 4, 1, 4\)"):
        coreml.emit(wrong, "f", {}, precision="fp32", states="io")


@pytest.mark.parametrize("case, message", [("states only", "needs an output"), ("twice", "more than one result"),
                                           ("fp32", "fp16 only"), ("kv", "only state_blend does")])
def test_functions_core_ml_cannot_hold_are_refused(case, message):
    """With states="mlstate": a Core ML state as the only output or written twice, and Core ML states in a float32
    build. In the device build as it is made: a KV cache the device writes (state_blend, ADR-029), which has no
    emitter yet."""
    state = "kv_k[0]" if case == "kv" else "conv[0]"
    states = [ir.StateDecl(state, state.split("[")[0].split("_")[0], (1, 4, 1, 1), "fp16", "fixed", "overwrite")]
    values = [ir.Value("h", (1, 4, 1, 1), "fp16", "bc1s"), ir.Value("st", (1, 4, 1, 1), "fp16", "bc1s"),
              ir.Value("n", (1, 4, 1, 1), "fp16", "bc1s")]
    ops = [ir.Op("op0", "ne.add", ["h", "st"], ["n"])]
    out = [ir.Port("n", "state_out", state)] + ([ir.Port("st", "again", state)] if case == "twice" else []) + \
        ([] if case == "states only" else [ir.Port("n", "hidden_out")])
    module = _function(values, ops, [ir.Port("h", "hidden"), ir.Port("st", "state", state)], out, states)
    with pytest.raises(coreml.EmitError, match=message):
        coreml.emit(module, "f", {}, precision="fp32" if case == "fp32" else "fp16",
                    states="io" if case == "kv" else "mlstate")


def test_a_constant_fold_that_overflows_fp16_is_refused():
    """2^8·exp(A_log) for a decay rate of 300 (P8b's two_part form, ADR-052) is 76,800, past fp16's 65,504: the
    emitter refuses the fold rather than put an infinity where the IR holds a number."""
    values = [ir.Value("x", (1, 4, 1, 1), "fp16", "bc1s"),
              ir.Value("a", (1, 4, 1, 1), "fp16", const={"inline": [[[[300.0]]] * 4]}),
              ir.Value("k", (), "fp16", const={"inline": 256.0}), ir.Value("ak", (1, 4, 1, 1), "fp16"),
              ir.Value("y", (1, 4, 1, 1), "fp16", "bc1s")]
    ops = [ir.Op("op0", "ne.mul", ["a", "k"], ["ak"]), ir.Op("op1", "ne.mul", ["x", "ak"], ["y"])]
    module = _function(values, ops, [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")])
    with pytest.raises(coreml.EmitError, match=r"op0 \(ne.mul\) folds its constants to a value float16 cannot hold"):
        coreml.emit(module, "f", {})
    values[1] = ir.Value("a", (1, 4, 1, 1), "fp16", const={"inline": [[[[200.0]]] * 4]})      # 51,200 fits
    coreml.emit(_function(values, ops, [ir.Port("x", "hidden")], [ir.Port("y", "hidden_out")]), "f", {})
