"""P5 `weights`: target encodings by fidelity mode. `exact` keeps every MLX affine weight as stored; fp16 holds a
bfloat16 value exactly unless it is below fp16's normal range, so a bfloat16 checkpoint, as the real ones are stored,
moves by little more than float32 rounding; a float32 one moves within the fp16 budget; `lut4-gN` palettizes the
projections, computing exactly what its tables hold, within its budget of the source; `int8-pc`, as a mode or for the
weights a selector chooses (the LM head), scales them per row, computing exactly what its codes and scales hold."""
import numpy as np
import pytest
from equivalence import Builder, random_inputs, runs

from soliton import interp, ir, quant
from soliton.ir import views
from soliton.lower import canonicalize, hoist, raising
from soliton.lower import weights as P5


def lowered(module):
    return hoist.run(raising.run(canonicalize.run(module)))


def test_exact_mode_keeps_every_affine_weight_as_stored(traced):
    module, _ = traced["decode/bf16"]
    after = P5.run(lowered(module), "exact")
    bound, store = P5.bind(after, traced["store/bf16"]), traced["store/bf16"]
    affine = [w for w in after.weights if w.source_format["kind"] == "affine"]
    assert affine
    for w in affine:
        for mine, source in zip(bound[w.id], store.load(w.path), strict=True):
            np.testing.assert_array_equal(mine, source)


@pytest.mark.parametrize("entry", ["decode/bf16", "prefill/bf16", "head/bf16"])
@pytest.mark.parametrize("mode", ["exact", "fp16"])
def test_a_bfloat16_checkpoint_moves_by_little_more_than_rounding(traced, entry, mode):
    module, weights = traced[entry]
    before = lowered(module)
    after = P5.run(before, mode)
    assert ir.verify(after) == []
    for a, b in zip(_outputs(before, weights), _outputs(after, P5.bind(after, traced["store/bf16"])), strict=True):
        assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max(), np.abs(a - b).max() / np.abs(a).max()


def _outputs(module, weights):
    rng, out = np.random.default_rng(0), []
    for name, instance in runs(module):
        f = module.function(name)
        result = interp.run(module, name, random_inputs(f, rng), weights, instance=instance)
        out += [result[p.value] for p in f.results]
    return out


def test_fp16_rounds_a_float32_checkpoint_within_its_budget(traced):
    module, weights = traced["prefill"]
    before = lowered(module)
    after = P5.run(before, "fp16")
    assert ir.verify(after) == []
    for a, b in zip(_outputs(before, weights), _outputs(after, P5.bind(after, traced["store"])), strict=True):
        assert np.abs(a - b).max() <= 2e-3 * np.abs(a).max(), np.abs(a - b).max() / np.abs(a).max()


def test_the_modes_record_their_encodings(traced):
    module, _ = traced["decode"]
    before = lowered(module)
    exact, fp16 = P5.run(before, "exact"), P5.run(before, "fp16")
    assert {w.target_encoding for w in exact.weights if w.source_format["kind"] == "affine"} == {"exact"}
    assert {w.target_encoding for w in exact.weights if w.source_format["kind"] != "affine"} == {"fp16"}
    assert {w.target_encoding for w in fp16.weights} == {"fp16"}
    f = fp16.function("block_linear")
    assert not any(v.dtype == "uint32" for v in f.values)
    assert not any("bits" in op.attrs for op in f.ops if op.kind.startswith("soliton."))
    assert any(v.dtype == "uint32" for v in exact.function("block_linear").values)
    with pytest.raises(ValueError, match="no weights pass"):
        P5.run(before, "lut4-g64")


def test_lut_mode_palettizes_the_projections_whose_rows_split_into_its_tables(traced):
    """Every affine weight of 32k rows becomes lut4-g32, read as its (O, I) uint4 indices; the DeltaNet's gate
    projections (one row per value head, 6 here) and every unquantized weight are fp16, the gates decoded."""
    module, _ = traced["decode"]
    after = P5.run(lowered(module), "lut4-g32")
    assert ir.verify(after) == []
    encodings = {w.path.rsplit(".", 2)[-2]: w.target_encoding for w in after.weights
                 if w.source_format["kind"] == "affine"}
    assert {k for k, e in encodings.items() if e == "fp16"} == {"in_proj_a", "in_proj_b"}
    assert {e for k, e in encodings.items() if k not in ("in_proj_a", "in_proj_b")} == {"lut4-g32"}
    assert {w.target_encoding for w in after.weights if w.source_format["kind"] != "affine"} == {"fp16"}
    refs = {w.id: w for w in after.weights}
    for f in after.functions:
        for v in f.values:
            if v.weight is not None and refs[v.weight].target_encoding == "lut4-g32":
                assert v.dtype == "uint4" and v.shape == (refs[v.weight].shape[0], refs[v.weight].shape[1] * 8)
        assert not any("bits" in op.attrs for op in f.ops if op.kind.startswith("soliton."))


def test_lut_modes_keep_projections_under_min_rows_in_fp16():
    """A projection of fewer than MIN_ROWS output channels stays fp16 even when its rows split into tables, as the
    DeltaNet gates of the 27B (48 rows) and the 0.8B (16) would in lut4-g8 and lut4-g16."""
    affine = {"kind": "affine", "bits": 4, "group_size": 64}
    for rows, mode, want in ((48, "lut4-g16", "fp16"), (16, "lut4-g8", "fp16"), (48, "lut4-g32", "fp16"),
                             (64, "lut4-g16", "lut4-g16"), (1024, "lut4-g32", "lut4-g32"), (1000, "lut4-g16", "fp16"),
                             (48, "exact", "exact")):
        ref = ir.WeightRef("w", "w", (rows, 80), affine, None, "sha256:" + "0" * 64)
        assert P5._target(ref, mode) == want, (rows, mode)
    assert P5.MIN_ROWS == 64


@pytest.mark.parametrize("entry, mode", [("decode", "lut4-g32"), ("prefill", "lut4-g32"), ("head", "lut4-g32"),
                                         ("decode", "lut4-g16"), ("prefill", "lut4-g8"), ("mtp.extend", "lut4-g32"),
                                         ("decode", "lut4-g16-pc"), ("head", "lut4-g16-pc")])
def test_lut_mode_computes_what_its_tables_hold(traced, entry, mode):
    """The palettized module run on its encoded data equals the fp16 module run on the matrices the tables decode to,
    bit for bit: the indices read in the stored layout, each row by its own table (and times its own scale)."""
    module, _ = traced[entry]
    before = lowered(module)
    lut, fp16 = P5.run(before, mode), P5.run(before, "fp16")
    palettized = P5.bind(lut, traced["store"])
    decoded = {**P5.bind(fp16, traced["store"]),
               **{k: v.dense() for k, v in palettized.items() if isinstance(v, views.Palettized)}}
    assert len(decoded) > sum(isinstance(v, views.Palettized) for v in palettized.values()) > 0
    for a, b in zip(_outputs(lut, palettized), _outputs(fp16, decoded), strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_scaled_lut_mode_keeps_the_bits_a_weight_is_stored_with():
    """lut4-g16-pc gives a projection of whole tables one scale per row beside them, of 16 entries for an MLX affine
    weight of 4 bits and of 4 for one of 2; one of 8 bits takes an int8-pc encoding, and a small projection fp16."""
    for rows, bits, want in ((64, 4, "lut4-g16-pc"), (72, 4, "fp16"), (48, 4, "fp16"), (64, 8, "int8-pc"),
                             (64, 2, "lut2-g16-pc"), (72, 2, "fp16"), (48, 2, "fp16"),
                             (72, 8, "int8-pc"), (48, 8, "fp16")):
        affine = {"kind": "affine", "bits": bits, "group_size": 64}
        assert P5._target(ir.WeightRef("w", "w", (rows, 80), affine, None, "sha256:" + "0" * 64), "lut4-g16-pc") == want


@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "prefill/bf16"])
def test_lut_mode_moves_the_tiny_model_within_its_budget(traced, entry):
    """A 16-entry table per 32 rows re-encodes the MLX weights: the tiny random model's outputs move by at most 15% of
    their largest value (measured below 7%); a wrong index order or table would move them by their whole size."""
    module, weights = traced[entry]
    before = lowered(module)
    after = P5.run(before, "lut4-g32")
    suffix = entry[entry.index("/"):] if "/" in entry else ""
    for a, b in zip(_outputs(before, weights), _outputs(after, P5.bind(after, traced["store" + suffix])), strict=True):
        assert np.abs(a - b).max() <= 0.15 * np.abs(a).max(), np.abs(a - b).max() / np.abs(a).max()


def test_lut_mode_weights_its_tables_by_the_calibration_statistics(traced):
    module, _ = traced["decode"]
    after = P5.run(lowered(module), "lut4-g32")
    palettized = [w for w in after.weights if w.target_encoding == "lut4-g32"]
    store = traced["store"]
    widths = {w.path: store.load(w.path)[0].shape[1] * 8 for w in palettized}
    rng = np.random.default_rng(0)
    importance = {path: rng.uniform(0, 1, width) ** 8 for path, width in widths.items()}
    plain, weighted = P5.bind(after, store), P5.bind(after, store, importance)
    w = palettized[0]
    assert not np.array_equal(plain[w.id].tables, weighted[w.id].tables)
    np.testing.assert_array_equal(weighted[w.id].indices, quant.palettize(
        quant.affine_to_dense(*store.load(w.path), 4, 64), 32, importance[w.path])[0])
    with pytest.raises(ValueError, match="no entry for"):
        P5.bind(after, store, {k: v for k, v in importance.items() if k != w.path})


def test_int8_mode_scales_the_projections_of_min_rows_or_more(traced):
    """Every affine weight of at least MIN_ROWS rows becomes int8-pc, read as its (O, I) int8 codes; the DeltaNet's
    gate projections (6 rows here) and every unquantized weight are fp16, as in the lut modes."""
    module, _ = traced["decode"]
    after = P5.run(lowered(module), "int8-pc")
    assert ir.verify(after) == []
    encodings = {w.path.rsplit(".", 2)[-2]: w.target_encoding for w in after.weights
                 if w.source_format["kind"] == "affine"}
    assert {k for k, e in encodings.items() if e == "fp16"} == {"in_proj_a", "in_proj_b"}
    assert {e for k, e in encodings.items() if k not in ("in_proj_a", "in_proj_b")} == {"int8-pc"}
    assert {w.target_encoding for w in after.weights if w.source_format["kind"] != "affine"} == {"fp16"}
    refs = {w.id: w for w in after.weights}
    for f in after.functions:
        for v in f.values:
            if v.weight is not None and refs[v.weight].target_encoding == "int8-pc":
                assert v.dtype == "int8" and v.shape == (refs[v.weight].shape[0], refs[v.weight].shape[1] * 8)
        assert not any("bits" in op.attrs for op in f.ops if op.kind.startswith("soliton."))
    affine = {"kind": "affine", "bits": 4, "group_size": 64}
    for rows, want in ((48, "fp16"), (63, "fp16"), (64, "int8-pc"), (1000, "int8-pc")):
        assert P5._target(ir.WeightRef("w", "w", (rows, 80), affine, None, "sha256:" + "0" * 64), "int8-pc") == want


@pytest.mark.parametrize("mode", ["exact", "fp16", "lut4-g32", "int8-pc"])
def test_the_lm_head_selector_makes_the_head_int8_in_any_mode(traced, mode):
    """`lm_head` chooses the weight of the projection that makes the logits: it is int8-pc in any mode, read as its
    int8 codes, and every other weight is the mode's; in a module that makes no logits it chooses nothing."""
    head = lowered(traced["head"][0])
    plain, mixed = P5.run(head, mode), P5.run(head, mode, ("lm_head",))
    assert ir.verify(mixed) == []
    chosen = P5.selected(head, ("lm_head",))
    assert [head.weight(w).path for w in chosen] == ["language_model.lm_head.weight"] and set(chosen.values()) == {
        "lm_head"}
    assert {w.id: w.target_encoding for w in mixed.weights} == {
        w.id: "int8-pc" if w.id in chosen else w.target_encoding for w in plain.weights}
    (w,) = chosen
    assert {v.dtype for f in mixed.functions for v in f.values if v.weight == w} == {"int8"}
    decode = lowered(traced["decode"][0])
    assert P5.selected(decode, ("lm_head",)) == {}
    assert [w.target_encoding for w in P5.run(decode, mode, ("lm_head",)).weights] == [
        w.target_encoding for w in P5.run(decode, mode).weights]


@pytest.mark.parametrize("entry, mode, int8", [("decode", "int8-pc", ()), ("prefill", "int8-pc", ()),
                                               ("head", "int8-pc", ()), ("head", "lut4-g32", ("lm_head",)),
                                               ("head/mixed", "exact", ("lm_head",)), ("mtp.draft", "int8-pc", ())])
def test_int8_computes_what_its_codes_and_scales_hold(traced, entry, mode, int8):
    """The scaled module run on its encoded data equals the fp16 module run on the matrices its codes and scales (and
    tables) decode to, bit for bit: each code read in the stored layout, times its own row's scale; an 8-bit head in
    groups of 32 ("…/mixed") is scaled from its matrix alike."""
    module, _ = traced[entry]
    store = traced["store" + (entry[entry.index("/"):] if "/" in entry else "")]
    before = lowered(module)
    scaled, fp16 = P5.run(before, mode, int8), P5.run(before, "fp16")
    data = P5.bind(scaled, store)
    assert any(isinstance(v, views.Scaled) for v in data.values())
    decoded = {**P5.bind(fp16, store),
               **{k: v.dense() for k, v in data.items() if isinstance(v, (views.Scaled, views.Palettized))}}
    for a, b in zip(_outputs(scaled, data), _outputs(fp16, decoded), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("entry", ["decode", "prefill", "head", "prefill/bf16", "head/mixed"])
def test_int8_mode_moves_the_tiny_model_within_its_budget(traced, entry):
    """Symmetric int8 per row re-encodes the MLX weights: the tiny random model's outputs move by at most 2% of their
    largest value (measured below 0.9%, against lut4-g32's 9.4%); a wrong row's scale or a code read in the wrong order
    would move them by their whole size."""
    module, weights = traced[entry]
    before = lowered(module)
    after = P5.run(before, "int8-pc")
    suffix = entry[entry.index("/"):] if "/" in entry else ""
    for a, b in zip(_outputs(before, weights), _outputs(after, P5.bind(after, traced["store" + suffix])), strict=True):
        assert np.abs(a - b).max() <= 0.02 * np.abs(a).max(), np.abs(a - b).max() / np.abs(a).max()


def test_the_int8_selectors_refuse_what_they_cannot_encode(traced):
    """A head projection whose weight is not an MLX affine one, and a selector Soliton does not have, are refused. An
    unquantized head as mlx-lm traces it (…/densehead: Flatten, a rank-2 linear, Unflatten) is such a projection."""
    b = Builder()
    x = b.value((1, 2, 8))
    b.op("soliton.linear", x, b.weight("head.weight", (96, 8)))
    module = b.module([x], [b.values[-1].id])
    module.functions[0].results[0].role = "logits"
    module.stage = "raised"
    with pytest.raises(ValueError, match="lm_head chooses head.weight, which is fp32: int8-pc re-encodes MLX affine "
                                         "weights"):
        P5.run(module, "fp16", ("lm_head",))
    with pytest.raises(ValueError, match="no int8 selector 'mlp'"):
        P5.run(module, "fp16", ("lm_head", "mlp"))
    with pytest.raises(ValueError, match=r"lm_head chooses \S*lm_head.weight, which is fp32"):
        P5.run(lowered(traced["head/densehead"][0]), "fp16", ("lm_head",))


def test_the_encoder_decodes_mlx_affine_as_the_interpreter_does():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 2 ** 32, (6, 16), dtype=np.uint32)
    scales, biases = rng.uniform(0.01, 0.1, (6, 2)).astype(np.float32), rng.uniform(-1, 1, (6, 2)).astype(np.float32)
    np.testing.assert_array_equal(quant.affine_to_dense(codes, scales, biases, 4, 64),
                                  interp.dequantize_affine(codes, scales, biases, 4, 64))


def test_bit_widths_the_encoders_do_not_take_are_refused(traced):
    module, _ = traced["decode"]
    before = lowered(module)
    w = next(w for w in before.weights if w.source_format["kind"] == "affine")
    odd = ir.Module(before.stage, before.metadata, before.functions,
                    [ir.WeightRef(x.id, x.path, x.shape, {**x.source_format, "bits": 3} if x is w else x.source_format,
                                  x.target_encoding, x.content_hash) for x in before.weights],
                    before.states, before.templates)
    with pytest.raises(ValueError, match="of 3 bits"):
        P5.run(odd, "exact")
    with pytest.raises(ValueError, match="3-bit"):
        quant.affine_to_dense(np.zeros((2, 3), np.uint32), np.ones((2, 1)), np.zeros((2, 1)), 3, 32)
    with pytest.raises(ValueError, match="3-bit"):
        interp.dequantize_affine(np.zeros((2, 3), np.uint32), np.ones((2, 1)), np.zeros((2, 1)), 3, 32)
