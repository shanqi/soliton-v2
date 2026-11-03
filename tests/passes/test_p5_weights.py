"""P5 `weights`: target encodings by fidelity mode. `exact` keeps every MLX affine weight as stored; fp16 holds a
bfloat16 value exactly unless it is below fp16's normal range, so a bfloat16 checkpoint, as the real ones are stored,
moves by little more than float32 rounding; a float32 one moves within the fp16 budget; `lut4-gN` palettizes the
projections, computing exactly what its tables hold, within its budget of the source."""
import numpy as np
import pytest
from equivalence import random_inputs, runs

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
                                         ("decode", "lut4-g16"), ("prefill", "lut4-g8")])
def test_lut_mode_computes_what_its_tables_hold(traced, entry, mode):
    """The palettized module run on its encoded data equals the fp16 module run on the matrices the tables decode to,
    bit for bit: the indices read in the stored layout, each row by its own table."""
    module, _ = traced[entry]
    before = lowered(module)
    lut, fp16 = P5.run(before, mode), P5.run(before, "fp16")
    palettized = P5.bind(lut, traced["store"])
    decoded = {**P5.bind(fp16, traced["store"]),
               **{k: v.dense() for k, v in palettized.items() if isinstance(v, views.Palettized)}}
    assert len(decoded) > sum(isinstance(v, views.Palettized) for v in palettized.values()) > 0
    for a, b in zip(_outputs(lut, palettized), _outputs(fp16, decoded), strict=True):
        np.testing.assert_array_equal(a, b)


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
