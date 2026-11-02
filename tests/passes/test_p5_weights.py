"""P5 `weights`: target encodings by fidelity mode. `exact` keeps every MLX affine weight as stored; fp16 holds a
bfloat16 value exactly unless it is below fp16's normal range, so a bfloat16 checkpoint, as the real ones are stored,
moves by little more than float32 rounding; a float32 one moves within the fp16 budget."""
import numpy as np
import pytest
from equivalence import random_inputs, runs

from soliton import interp, ir, quant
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
    with pytest.raises(ValueError, match="no weights pass yet"):
        P5.run(before, "lut4-g16")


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
