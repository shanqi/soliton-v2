"""P6 `layout_bc1s`: within tolerance of the interpreter on the tiny model's entry points (after P1–P3 and P5 in fp16,
`exact`, `lut4-g32` or `int8-pc` mode), the hidden ports converted between layouts, and the blocks' dense work in
Neural Engine ops over BC1S, the `exact` projections in M0's grouped-conv decomposition, the palettized and scaled ones
1×1 convs over their compressed kernels."""
from collections import Counter

import numpy as np
import pytest
from equivalence import ENTRIES, Builder, random_inputs, runs

from soliton import interp, ir
from soliton.ir.verify import unsafe_constant
from soliton.lower import canonicalize, hoist, layout, raising
from soliton.lower import weights as P5


def lowered(module, mode="fp16", int8=()):
    return P5.run(hoist.run(raising.run(canonicalize.run(module))), mode, int8)


def with_rope_rounding(module):
    """The module with MLX's rounding of RoPE's result to its dtype, as a cast after each soliton.rotate: the
    interpreter rounds at casts only, and P6 casts its lowered rotation (float32 tables) back to bfloat16."""
    functions = []
    for f in module.functions:
        values, ops, extra = f.value_map(), [], []
        for op in f.ops:
            out = values[op.results[0]] if op.results else None
            if op.kind == "soliton.rotate" and out.dtype in ("bf16", "fp16"):
                raw = ir.Value(f"{out.id}.raw", out.shape, "fp32")
                extra.append(raw)
                ops += [ir.Op(op.id, op.kind, op.operands, [raw.id], op.attrs, op.provenance),
                        ir.Op(f"{op.id}.round", "soliton.cast", [raw.id], [out.id], {"dtype": out.dtype},
                              {"params": [], "passes": []})]
            else:
                ops.append(op)
        functions.append(ir.Function(f.name, f.entry, f.args, f.results, f.states, [*f.values, *extra], ops,
                                     f.regions))
    return ir.Module(module.stage, module.metadata, functions, module.weights, module.states, module.templates)


def to_port(array, value):
    """A standard (B, S, C) array, or a (B, S, 1, D) one of a head's values, in a port's layout."""
    if value.layout == "bc1s_heads":
        return np.transpose(array, (0, 2, 3, 1))
    return np.transpose(array, (0, 2, 1))[:, :, None, :] if value.layout == "bc1s" else array


def from_port(array, value):
    return np.transpose(array[:, :, 0, :], (0, 2, 1)) if value.layout == "bc1s" else array


@pytest.mark.parametrize("mode", ["fp16", "exact", "lut4-g32", "lut4-g16-pc", "int8-pc"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_bc1s_keeps_every_entry_point_within_tolerance(traced, entry, mode):
    """Relative to each result's largest value: 5e-6 in float32; in bfloat16 5e-4, since a path through mlx-lm's cast
    back to bfloat16 may flip a rounding where the float32 arithmetic differs by an ulp. A bfloat16 reference gets
    RoPE's rounding, which MLX does and P6's cast back to the declared dtype does too (with_rope_rounding). In `exact`
    mode the 4-bit projections take the decomposition, which only reorders the sums; in `lut4-g32` and `int8-pc` they
    are 1×1 convs over the palettized or scaled kernels, as over dense ones. The bfloat16 casts magnify the float32
    sums' different orders by the mode's weights, by how many roundings flip, which depends on the inputs: over three
    seeds and three real lengths each, the multi-row entries measured up to 1.4e-4 for prefill in lut4-g32 and 1.9e-4
    in int8-pc (whose weights, a code times an fp16 scale, hold up to 18 significant bits), and 1.7e-4 for verify in
    exact and fp16 (2.2e-5 in lut4-g32, 9.2e-5 in int8-pc); in float32 every mode is within 1e-6. A bfloat16 key is
    what RoPE's rounding gives, with nothing after it to average a flip: it may be one bfloat16 step off. A gemma4
    block, with six norms in a row of sublayers, magnifies a flip more: over four seeds up to 3.4e-4 in exact and fp16,
    5.2e-4 in lut4-g32 and 8.4e-4 in int8-pc (its float32 blocks are within 2.1e-6), so its bound is 1e-3."""
    module, _ = traced[entry]
    before = lowered(module, mode)
    after = layout.run(before)
    if entry.endswith("bf16"):
        before = with_rope_rounding(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    rng = np.random.default_rng(0)
    for name, instance in runs(before):
        f, g = before.function(name), after.function(name)
        inputs = random_inputs(f, rng)
        fv, gv = f.value_map(), g.value_map()
        mine = interp.run(before, name, inputs, weights, instance=instance)
        theirs = interp.run(after, name, {q.value: to_port(inputs[p.value], gv[q.value])
                                          for p, q in zip(f.args, g.args, strict=True)}, weights, instance=instance)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], from_port(theirs[q.value], gv[q.value])
            tolerance = 1e-3 if entry.endswith("gemma4-bf16") else 5e-4 if entry.endswith("bf16") else 5e-6
            ulp = 2.0 ** -7 if entry.endswith("bf16") and p.role == "kv_k_out" else 0
            np.testing.assert_allclose(b, a, rtol=ulp, atol=tolerance * float(np.abs(a).max()),
                                       err_msg=f"{name} {instance} {p.role}")
        assert all(fv[p.value].layout == "std" for p in f.args)


@pytest.mark.parametrize("entry", ENTRIES)
def test_every_inline_constant_is_safe_in_fp16(traced, entry):
    """The verifier's rule for Neural Engine regions holds before P10 assigns them: the norms carry no ε below fp16's
    smallest normal (M0's norm form)."""
    after = layout.run(lowered(traced[entry][0]))
    unsafe = [(f.name, v.id, v.const["inline"]) for f in after.functions if f.entry != "reference"
              for v in f.values if v.const and "inline" in v.const and unsafe_constant(v)]
    assert unsafe == []


def test_the_dense_work_runs_in_ne_ops_over_bc1s(traced):
    after = layout.run(lowered(traced["decode"][0]))
    for name in ("block_linear", "block_full"):
        f = after.function(name)
        kinds = Counter(op.kind for op in f.ops)
        assert not {"soliton.linear", "soliton.glu_mlp", "soliton.rms_norm", "soliton.residual_add"} & set(kinds)
        assert kinds["ne.conv1x1"] >= 7, kinds
        hidden = next(p for p in f.args if p.role == "hidden")
        assert f.value_map()[hidden.value].layout == "bc1s"
    f = after.function("block_full")
    producer = {r: op for op in f.ops for r in op.results}
    assert not any(op.kind == "soliton.rotate" for op in f.ops)
    left = [op for op in f.ops if op.kind == "mlx.Transpose"]          # only attention's output, until P7
    assert len(left) == 1 and producer[left[0].operands[0]].kind == "soliton.attention"


def test_a_norm_without_a_safe_fp16_form_is_refused():
    def module(eps, kind):
        b = Builder()
        x = b.value((1, 2, 8))
        attrs = {"eps": eps} if kind == "soliton.l2_norm" else {"eps": eps}
        out = b.op(kind, *([x, b.weight("norm.weight", (8,))] if kind == "soliton.rms_norm" else [x]), **attrs)
        return b.module([x], [out])
    with pytest.raises(ValueError, match="without ε"):
        layout.run(module(0.0, "soliton.rms_norm"))
    with pytest.raises(ValueError, match="overflows fp16"):
        layout.run(module(1e-12, "soliton.l2_norm"))
    assert ir.verify(layout.run(module(1e-6, "soliton.rms_norm"))) == []


@pytest.mark.parametrize("entry", ["decode", "prefill", "head"])
def test_exact_mode_reads_its_compressed_kernels_only_as_grouped_conv_weights(traced, entry):
    """No projection is left; each int4 kernel feeds a grouped conv's weight directly (no run-time op between a
    compressed constant and its consumer, EXP-0005), and the module validates against the format's schema."""
    import json
    import pathlib

    import jsonschema

    after = layout.run(lowered(traced[entry][0], "exact"))
    for f in after.functions:
        if f.entry == "reference":
            continue
        assert not {"soliton.linear", "soliton.glu_mlp"} & {op.kind for op in f.ops}, f.name
        compressed = {v.id for v in f.values if v.dtype in ("int4", "int8")}
        reads = [(op.kind, i) for op in f.ops for i, o in enumerate(op.operands) if o in compressed]
        assert reads and set(reads) == {("ne.grouped_conv1x1", 1)}, (f.name, reads)
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json")
                        .read_text())
    jsonschema.validate(ir.to_dict(after), schema)


@pytest.mark.parametrize("bits, group", [(2, 64), (4, 32), (4, 128), (8, 64), (8, 128)])
def test_the_decomposition_holds_for_each_affine_format(bits, group):
    """Within 1e-5 of the dequantized projection for 2-, 4- and 8-bit codes and each group size, codes at their
    extremes included."""
    rng = np.random.default_rng(bits * group)
    o, i, s = 6, 256, 5
    q = rng.integers(0, 2 ** bits, (o, i)).astype(np.uint32)
    q[0, :2] = 0, 2 ** bits - 1
    packed = (q.reshape(o, i * bits // 32, 32 // bits) << (np.arange(32 // bits, dtype=np.uint32) * bits)).sum(
        -1, dtype=np.uint32)
    scales, biases = (rng.standard_normal((o, i // group)).astype(np.float32) * 0.1 for _ in range(2))
    b = Builder()
    x = b.value((1, s, i))
    w = b.weight("proj.weight", packed.shape, "uint32")
    y = b.op("soliton.linear", x, w, bits=bits, group_size=group)
    module = b.module([x], [y])
    affine = {"kind": "affine", "bits": bits, "group_size": group}
    module.weights = [ir.WeightRef("proj.weight", "proj.weight", packed.shape, affine, "exact", "sha256:" + "0" * 64)]
    after = layout.run(module)
    assert ir.verify(after) == []
    weights = {"proj.weight": (packed, scales, biases)}
    data = rng.standard_normal((1, s, i)).astype(np.float32)
    want = data @ interp.dequantize_affine(packed, scales, biases, bits, group).T
    g = after.function("f")
    got = interp.run(after, "f", {g.args[0].value: to_port(data, g.value_map()[g.args[0].value])}, weights)
    got = from_port(got[g.results[0].value], g.value_map()[g.results[0].value])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5 * float(np.abs(want).max()))
    kinds = Counter(op.kind for op in g.ops)
    assert kinds["ne.grouped_conv1x1"] == 1 and kinds["ne.conv1x1"] == 1, kinds


@pytest.mark.parametrize("entry", ["decode/mixed", "prefill/mixed", "head/mixed"])
def test_exact_mode_takes_each_layers_own_bits_and_group_size(traced, entry):
    """8-bit down projections in groups of 128, 2-bit up projections, whose codes are kept in int4, and an 8-bit LM head
    in groups of 32 beside 4-bit group-64 layers: each
    projection's decomposition reads its own format, within 5e-6 of the dequantized reference."""
    module, _ = traced[entry]
    before = lowered(module, "exact")
    after = layout.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store/mixed"])
    rng = np.random.default_rng(0)
    for name, instance in runs(before):
        f, g = before.function(name), after.function(name)
        inputs = random_inputs(f, rng)
        gv = g.value_map()
        mine = interp.run(before, name, inputs, weights, instance=instance)
        theirs = interp.run(after, name, {q.value: to_port(inputs[p.value], gv[q.value])
                                          for p, q in zip(f.args, g.args, strict=True)}, weights, instance=instance)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], from_port(theirs[q.value], gv[q.value])
            np.testing.assert_allclose(b, a, rtol=0, atol=5e-6 * float(np.abs(a).max()), err_msg=f"{name} {p.role}")
    kernels = {(v.dtype, v.shape[1]) for f in after.functions for v in f.values
               if (v.const or {}).get("exact") == "codes"}                     # (storage, group size)
    assert kernels == ({("int8", 32)} if entry.startswith("head") else {("int8", 128), ("int4", 64)}), kernels


@pytest.mark.parametrize("entry", ["decode", "prefill", "head"])
def test_lut_mode_reads_its_palettized_kernels_only_as_conv_weights(traced, entry):
    """Every palettized constant is a 1×1 conv's (O, I, 1, 1) kernel, read directly (no run-time op between a
    compressed constant and its consumer, EXP-0005); the module validates against the format's schema."""
    import json
    import pathlib

    import jsonschema

    after = layout.run(lowered(traced[entry][0], "lut4-g32"), head_shards=4 if entry == "head" else 1)
    refs = {w.id: w for w in after.weights}
    for f in after.functions:
        if f.entry == "reference":
            continue
        assert not {"soliton.linear", "soliton.glu_mlp"} & {op.kind for op in f.ops}, f.name
        palettized = {v.id: v for v in f.values if v.dtype == "uint4"}
        reads = [(op.kind, i) for op in f.ops for i, o in enumerate(op.operands) if o in palettized]
        assert reads and set(reads) == {("ne.conv1x1", 1)}, (f.name, reads)
        for v in palettized.values():
            assert len(v.shape) == 4 and v.shape[2:] == (1, 1)
            assert refs[v.weight].target_encoding == "lut4-g32"
            assert "rows" not in v.const or all(r % 32 == 0 for r in v.const["rows"])
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json")
                        .read_text())
    jsonschema.validate(ir.to_dict(after), schema)


@pytest.mark.parametrize("entry", ["decode", "prefill", "head"])
def test_a_palettized_weight_with_scales_is_a_conv_over_its_entries_then_a_multiply(traced, entry):
    """Every `entries` constant is a 1×1 conv's kernel, and the one reader of that conv multiplies it by the `scales`
    of the same rows of the same weight; no constant reads the weight in any other way."""
    after = layout.run(lowered(traced[entry][0], "lut4-g16-pc"), head_shards=4 if entry == "head" else 1)
    refs = {w.id: w for w in after.weights}
    for f in after.functions:
        if f.entry == "reference":
            continue
        values = f.value_map()
        convs = 0
        for op in f.ops:
            consts = [values[o].const or {} for o in op.operands]
            parts = [c.get("palette") for c in consts]
            if "entries" in parts:
                (reader,) = [r for r in f.ops if op.results[0] in r.operands]
                assert (op.kind, parts, reader.kind) == ("ne.conv1x1", [None, "entries"], "ne.mul"), f.name
                scales = values[reader.operands[1]]
                assert scales.const == {**consts[1], "palette": "scales"}
                assert scales.shape == (1, values[op.operands[1]].shape[0], 1, 1) and \
                    scales.dtype == values[op.results[0]].dtype
                convs += 1
        read = [v for v in f.values if v.weight is not None and refs[v.weight].target_encoding == "lut4-g16-pc"]
        assert convs > 0 and all("palette" in v.const for v in read if any(v.id in op.operands for op in f.ops)), f.name


def test_head_shards_of_a_palettized_head_hold_whole_tables():
    """Five shards of 96 rows in tables of 32: the bounds fall on table boundaries, every shard non-empty; more shards
    than tables are refused."""
    b = Builder()
    x = b.value((1, 2, 8))
    w = b.weight("head.weight", (96, 8), "uint4")
    b.op("soliton.linear", x, w)
    module = b.module([x], [b.values[-1].id], roles=["hidden"])
    module.functions[0].results[0].role = "logits"
    module.weights[0].target_encoding = "lut4-g32"
    module.stage = "raised"
    for shards, rows in ((3, [[0, 32], [32, 64], [64, 96]]), (2, [[0, 32], [32, 96]])):
        after = layout.run(module, head_shards=shards)
        assert [v.const["rows"] for v in after.functions[0].values if v.dtype == "uint4" and "rows" in v.const] == rows
    with pytest.raises(ValueError, match="in tables of 32"):
        layout.run(module, head_shards=4)


@pytest.mark.parametrize("entry, mode, int8", [("decode", "int8-pc", ()), ("prefill", "int8-pc", ()),
                                               ("head", "int8-pc", ()), ("head", "lut4-g32", ("lm_head",))])
def test_int8_reads_its_scaled_kernels_only_as_conv_weights(traced, entry, mode, int8):
    """Every scaled constant is a 1×1 conv's (O, I, 1, 1) kernel of int8 codes, read directly (no run-time op between
    a compressed constant and its consumer, EXP-0005); a scaled head's four shards take its 1024 rows a quarter each;
    the module validates against the format's schema."""
    import json
    import pathlib

    import jsonschema

    after = layout.run(lowered(traced[entry][0], mode, int8), head_shards=4 if entry == "head" else 1)
    refs = {w.id: w for w in after.weights}
    for f in after.functions:
        if f.entry == "reference":
            continue
        assert not {"soliton.linear", "soliton.glu_mlp"} & {op.kind for op in f.ops}, f.name
        scaled = {v.id: v for v in f.values if v.dtype == "int8" and v.weight is not None}
        reads = [(op.kind, i) for op in f.ops for i, o in enumerate(op.operands) if o in scaled]
        assert reads and set(reads) == {("ne.conv1x1", 1)}, (f.name, reads)
        for v in scaled.values():
            assert len(v.shape) == 4 and v.shape[2:] == (1, 1) and "exact" not in v.const
            assert refs[v.weight].target_encoding == "int8-pc"
    if entry == "head":
        assert sorted(v.const["rows"] for f in after.functions for v in f.values if v.dtype == "int8") == [
            [0, 256], [256, 512], [512, 768], [768, 1024]]
    schema = json.loads((pathlib.Path(__file__).resolve().parents[2] / "schemas" / "soliton-ir.v1.schema.json")
                        .read_text())
    jsonschema.validate(ir.to_dict(after), schema)


def test_head_shards_of_a_scaled_head_are_cut_anywhere():
    """Five shards of 96 rows scaled per row: the bounds need fall on no table, so the shards are as even as rows
    allow; more shards than rows are refused."""
    b = Builder()
    x = b.value((1, 2, 8))
    w = b.weight("head.weight", (96, 8), "int8")
    b.op("soliton.linear", x, w)
    module = b.module([x], [b.values[-1].id], roles=["hidden"])
    module.functions[0].results[0].role = "logits"
    module.weights[0].target_encoding = "int8-pc"
    module.stage = "raised"
    after = layout.run(module, head_shards=5)
    assert ir.verify(after) == []
    assert [v.const["rows"] for v in after.functions[0].values if v.dtype == "int8" and "rows" in v.const] == [
        [0, 19], [19, 38], [38, 57], [57, 76], [76, 96]]
    with pytest.raises(ValueError, match="97 head shards for 96 rows of logits$"):
        layout.run(module, head_shards=97)


def test_the_verifier_checks_each_weight_view_against_its_stored_array():
    """A view's declared shape and dtype must be what its rows, exact part, perm and unit axes make of the stored
    array."""
    affine = {"kind": "affine", "bits": 4, "group_size": 64}

    def module(*consts):
        values = [ir.Value(f"c{i}", shape, dtype, "bc1s", None, const)
                  for i, (shape, dtype, const) in enumerate(consts)]
        f = ir.Function("f", "block", [], [ir.Port(v.id, f"r{i}") for i, v in enumerate(values)], [], values, [])
        refs = [ir.WeightRef("w", "w", (8, 16), affine, "exact", "sha256:" + "0" * 64),
                ir.WeightRef("d", "d", (6, 4), {"kind": "fp32"}, "fp16", "sha256:" + "0" * 64),
                ir.WeightRef("p", "p", (64, 2), affine, "lut4-g32", "sha256:" + "0" * 64),
                ir.WeightRef("q", "q", (64, 8), affine, "lut4-g32", "sha256:" + "0" * 64),
                ir.WeightRef("s", "s", (64, 2), affine, "int8-pc", "sha256:" + "0" * 64),
                ir.WeightRef("r", "r", (64, 2), affine, "lut4-g16-pc", "sha256:" + "0" * 64)]
        return ir.verify(ir.Module("lowered", {}, [f], refs))
    good = [((2 * 8, 64, 1, 1), "int4", {"weight": "w", "exact": "codes"}),
            ((8, 2, 1, 1), "fp16", {"weight": "w", "exact": "bias"}),
            ((2 * 3, 64, 1, 1), "int4", {"weight": "w", "rows": [5, 8], "exact": "codes"}),
            ((4, 6, 1, 1), "fp16", {"weight": "d", "perm": [1, 0]}), ((8, 16), "uint32", {"weight": "w"}),
            ((64, 16, 1, 1), "uint4", {"weight": "p"}), ((32, 16), "uint4", {"weight": "p", "rows": [32, 64]}),
            ((64, 16, 1, 1), "int8", {"weight": "s"}), ((5, 16), "int8", {"weight": "s", "rows": [3, 8]}),
            ((64, 16), "uint4", {"weight": "r"}), ((64, 16, 1, 1), "uint4", {"weight": "r", "palette": "entries"}),
            ((1, 64, 1, 1), "fp16", {"weight": "r", "palette": "scales"}),
            ((1, 16, 1, 1), "fp16", {"weight": "r", "rows": [16, 32], "palette": "scales"})]
    assert module(*good) == []
    for bad, message in [(((8, 64, 1, 1), "int4", {"weight": "w", "exact": "codes"}), "exact codes view"),
                         (((2 * 8, 64, 1, 1), "int8", {"weight": "w", "exact": "codes"}), "exact codes view"),
                         (((3, 2, 1, 1), "fp16", {"weight": "w", "rows": [6, 9], "exact": "bias"}), "takes rows"),
                         (((6, 4, 1, 1), "fp16", {"weight": "d", "perm": [1, 0]}), "no unit axes make"),
                         (((8, 2, 1, 1), "fp16", {"weight": "d", "exact": "bias"}), "not an MLX affine weight"),
                         (((32, 16, 1, 1), "uint4", {"weight": "p", "rows": [16, 48]}), "span 32 rows"),
                         (((64, 16, 1, 1), "fp16", {"weight": "p"}), "uint4 indices"),
                         (((64, 64, 1, 1), "int4", {"weight": "q", "exact": "codes"}), "which is encoded lut4-g32"),
                         (((6, 4, 1, 1), "uint4", {"weight": "d"}), "but d is encoded fp16"),
                         (((8, 16), "uint4", {"weight": "w"}), "but w is encoded exact"),
                         (((16, 64, 1, 1), "uint4", {"weight": "p"}), "no unit axes make"),
                         (((16, 64, 1, 1), "uint4", {"weight": "p", "perm": [1, 0]}), "declares a perm"),
                         (((64, 16, 1, 1), "fp16", {"weight": "s"}), "whose constants are int8 codes"),
                         (((64, 16, 1, 1), "uint4", {"weight": "s"}), "whose constants are int8 codes"),
                         (((64, 16, 1, 1), "int8", {"weight": "p"}), "whose constants are uint4 indices"),
                         (((2 * 64, 64, 1, 1), "int8", {"weight": "s", "exact": "codes"}),
                          "which is encoded int8-pc"),
                         (((6, 4, 1, 1), "int8", {"weight": "d"}), "int8, which reads codes scaled per row, but d is "
                                                                   "encoded fp16"),
                         (((8, 16), "int8", {"weight": "w"}), "but w is encoded exact"),
                         (((16, 64, 1, 1), "int8", {"weight": "s"}), "no unit axes make of s's codes"),
                         (((16, 64, 1, 1), "int8", {"weight": "s", "perm": [1, 0]}), "declares a perm; scaled s"),
                         (((5, 16), "int8", {"weight": "s", "rows": [60, 65]}), "takes rows [60, 65) of s"),
                         (((1, 64, 1, 1), "fp16", {"weight": "p", "palette": "scales"}),
                          "reads the scales of p, which is encoded lut4-g32"),
                         (((64, 16, 1, 1), "uint4", {"weight": "p", "palette": "entries"}),
                          "reads the entries of p, which is encoded lut4-g32"),
                         (((1, 64, 1, 1), "uint4", {"weight": "r", "palette": "scales"}), "r's scales are float"),
                         (((1, 32, 1, 1), "fp16", {"weight": "r", "palette": "scales"}), "r's 64 scales"),
                         (((64, 16, 1, 1), "fp16", {"weight": "r", "palette": "entries"}), "uint4 indices"),
                         (((1, 24, 1, 1), "fp16", {"weight": "r", "rows": [0, 24], "palette": "scales"}),
                          "span 16 rows")]:
        problems = module(bad)
        assert any(message in p for p in problems), (bad, problems)
