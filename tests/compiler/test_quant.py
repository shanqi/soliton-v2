"""soliton.quant's palettizing encoder (`lut4-gN`, 08-weights.md): one 16-entry table per N output channels, a weighted
1-D k-means of the channels' values, every value its nearest entry, the entries fp16 with its subnormals zero; the same
with a scale per channel (`lut4-gN-pc`); and its per-row int8 encoder (`int8-pc`): symmetric codes, one fp16 scale per
row, max|w| / 127 and never below 2^-14."""
import numpy as np
import pytest

from soliton import quant
from soliton.ir import views

rng = np.random.default_rng(0)


def weighted_error(w, palette, importance):
    return float(((palette.dense() - w) ** 2 * importance).sum())


def lloyd(values, weights, k=16, iterations=200):
    """Plain weighted 1-D Lloyd over the values themselves, from the same weighted quantiles: palettize()'s first
    start, whose fixed point it keeps unless the second start does better."""
    order = np.argsort(values)
    v, wt = values[order], weights[order]
    c = v[np.searchsorted(np.cumsum(wt), wt.sum() * (np.arange(k) + 0.5) / k)]
    for _ in range(iterations):
        a = np.searchsorted((c[1:] + c[:-1]) / 2, v)
        sw = np.bincount(a, wt, k)
        c = np.sort(np.where(sw > 0, np.bincount(a, wt * v, k) / np.where(sw > 0, sw, 1), c))
    return c


def test_a_table_per_group_of_rows_whose_entries_are_fp16_and_sorted():
    w = rng.standard_normal((64, 48)).astype(np.float32) * 0.05
    indices, tables = quant.palettize(w, 32)
    assert indices.shape == (64, 48) and indices.dtype == np.uint8 and indices.max() < 16
    assert tables.shape == (2, 16) and tables.dtype == np.float32
    np.testing.assert_array_equal(tables, tables.astype(np.float16).astype(np.float32))
    assert (np.diff(tables, axis=1) >= 0).all()


def test_every_value_takes_its_nearest_entry():
    w = rng.standard_normal((32, 40)).astype(np.float32)
    palette = views.Palettized(*quant.palettize(w, 16))
    table = np.repeat(palette.tables, 16, 0)
    nearest = np.abs(w[:, :, None] - table[:, None, :]).min(-1)
    np.testing.assert_array_equal(np.abs(palette.dense() - w), nearest)


def test_sixteen_values_a_group_are_kept_exactly():
    levels = np.sort(rng.choice(np.arange(-40, 40), 16, replace=False)).astype(np.float32) / 64
    w = rng.choice(levels, (32, 24))
    palette = views.Palettized(*quant.palettize(w, 32))
    np.testing.assert_array_equal(palette.dense(), w)


def test_entries_below_fp16s_smallest_normal_are_zero():
    """The Neural Engine flushes fp16 subnormals, so a table holds none: a centroid of 3e-5 is zero."""
    levels = np.array([3e-5, *np.arange(1, 16) / 8], np.float32)
    _, tables = quant.palettize(np.random.default_rng(1).choice(levels, (32, 24)), 32)
    np.testing.assert_array_equal(tables[0], [0, *np.arange(1, 16) / 8])


@pytest.mark.parametrize("bins", [quant.BINS, 1024])
def test_the_k_means_costs_no_more_than_lloyd_on_the_values(monkeypatch, bins):
    """Its weighted cost is within 1% of Lloyd's on the values from the weighted quantiles, both on the sorted values
    (8,192 here, at most BINS) and on a histogram (BINS made 1,024)."""
    monkeypatch.setattr(quant, "BINS", bins)
    local = np.random.default_rng(1)
    w = (local.standard_t(4, (32, 256)) * 0.02).astype(np.float32)
    importance = local.uniform(0.1, 3.0, 256) ** 4
    palette = views.Palettized(*quant.palettize(w, 32, importance))
    table = quant.to_fp16(lloyd(w.ravel().astype(np.float64), np.tile(importance, 32)))
    reference = views.Palettized(np.searchsorted((table[1:] + table[:-1]) / 2, w).astype(np.uint8), table[None])
    assert weighted_error(w, palette, importance) <= 1.01 * weighted_error(w, reference, importance)


def test_importance_spends_the_entries_where_the_inputs_are_large():
    """Weighted by its input channels' mean squares, the output error E‖(Ŵ − W)x‖² falls, here where one channel's
    inputs are a hundred times the others'."""
    local = np.random.default_rng(2)
    w = local.standard_normal((32, 64)).astype(np.float32)
    scale = np.ones(64)
    scale[5] = 100.0
    x = local.standard_normal((4000, 64)) * scale
    importance = (x ** 2).mean(0)
    plain = views.Palettized(*quant.palettize(w, 32)).dense()
    weighted = views.Palettized(*quant.palettize(w, 32, importance)).dense()
    assert np.linalg.norm(x @ (weighted - w).T) < 0.75 * np.linalg.norm(x @ (plain - w).T)


def test_it_is_deterministic():
    w = rng.standard_normal((96, 64)).astype(np.float32)
    importance = rng.uniform(0, 2, 64)
    a, b = quant.palettize(w, 32, importance), quant.palettize(w, 32, importance)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("bins", [quant.BINS, 64])
def test_chunks_do_not_change_the_tables(monkeypatch, bins):
    """On the sorted values (2,048 a table) and on a histogram (BINS made 64)."""
    monkeypatch.setattr(quant, "BINS", bins)
    w = rng.standard_normal((128, 64)).astype(np.float32)
    whole, chunked = quant.palettize(w, 32), quant.palettize(w, 32, chunk=32 * 64)
    for x, y in zip(whole, chunked, strict=True):
        np.testing.assert_array_equal(x, y)


def test_what_it_refuses():
    w = np.zeros((48, 8), np.float32)
    with pytest.raises(ValueError, match="do not split"):
        quant.palettize(w, 32)
    for bad in (np.ones(7), -np.ones(8), np.zeros(8), np.full(8, np.nan)):
        with pytest.raises(ValueError, match="importance"):
            quant.palettize(w, 16, bad)
    with pytest.raises(ValueError, match="no encoder"):
        quant.encode(w, {"kind": "fp32"}, "lut4-g7")


def test_an_affine_weight_is_palettized_from_the_matrix_it_stands_for():
    codes = rng.integers(0, 2 ** 32, (32, 8), dtype=np.uint32)
    scales, biases = rng.uniform(0.01, 0.02, (32, 1)), rng.uniform(-0.1, 0.1, (32, 1))
    dense = quant.affine_to_dense(codes, scales, biases, 4, 64)
    indices, tables = quant.encode((codes, scales, biases), {"kind": "affine", "bits": 4, "group_size": 64}, "lut4-g32")
    np.testing.assert_array_equal(indices, quant.palettize(dense, 32)[0])
    assert np.abs(views.Palettized(indices, tables).dense() - dense).max() < 0.25 * np.abs(dense).max()
    assert quant.lut_format("lut4-g32") == (4, 32) and quant.lut_format("exact") is None


@pytest.mark.parametrize("width, sigmas", [(5120, 100), (17408, 300)])
def test_a_lone_value_far_from_the_rest_keeps_an_entry(width, sigmas):
    """Lloyd from the weighted quantiles alone moves toward a lone large weight by less than a histogram bin per step
    and stops short of it; the weighted D² start reaches it, and the cheaper fixed point is kept."""
    w = (np.random.default_rng(width).standard_normal((32, width)) * 0.02).astype(np.float32)
    w[7, 11] = 0.02 * sigmas
    palette = views.Palettized(*quant.palettize(w, 32))
    assert palette.dense()[7, 11] == quant.to_fp16(w[7, 11])


def test_importance_is_capped_at_its_multiple_of_the_median(monkeypatch):
    local = np.random.default_rng(3)
    w = local.standard_normal((32, 64)).astype(np.float32)
    importance = np.ones(64)
    importance[5] = 1e7
    capped = np.minimum(importance, quant.IMPORTANCE_CAP)
    for x, y in zip(quant.palettize(w, 32, importance), quant.palettize(w, 32, capped), strict=True):
        np.testing.assert_array_equal(x, y)
    monkeypatch.setattr(quant, "IMPORTANCE_CAP", np.inf)
    assert not np.array_equal(quant.palettize(w, 32, importance)[1], quant.palettize(w, 32, capped)[1])


@pytest.mark.parametrize("bins", [quant.BINS, 4])
def test_a_tables_result_does_not_depend_on_its_place_in_a_chunk(monkeypatch, bins):
    """Grid-valued tables tie at midpoints, where a search over all of a chunk's rows at once once resolved ties by
    the row's place (third review): two identical tables in one call, and either alone, are encoded alike, on the
    sorted values and on a histogram (BINS made 4)."""
    monkeypatch.setattr(quant, "BINS", bins)
    w = (np.array([4, 12, 10, 12, 1, 3, -2, 5, -9, -2, -11, 0, 8, 12, 8, -13]) / 8).reshape(8, 2).astype(np.float32)
    h = np.array([0.1, 0.3])
    indices, tables = quant.palettize(np.vstack([w, w]), 8, h)
    np.testing.assert_array_equal(tables[0], tables[1])
    np.testing.assert_array_equal(indices[:8], indices[8:])
    for x, y in zip((indices[:8], tables[:1]), quant.palettize(w, 8, h), strict=True):
        np.testing.assert_array_equal(x, y)


def test_a_small_table_is_encoded_from_its_values_themselves():
    """A table of at most BINS values runs on the sorted values rather than a histogram, so eight values far apart in
    scale keep their own entries."""
    v = np.array([[0, .01, .02, .03, .04, .05, .06, 1]], np.float32)
    np.testing.assert_array_equal(views.Palettized(*quant.palettize(v, 1)).dense(), quant.to_fp16(v))


def test_int8_pc_scales_each_row_by_its_largest_value():
    """Each row's scale is max|w| / 127 in fp16; its largest value keeps the code ±127 and every value its nearest
    code, within half a scale of it."""
    w = (rng.standard_normal((48, 96)) * rng.uniform(0.01, 3, (48, 1))).astype(np.float32)
    codes, scales = quant.scale_rows(w)
    assert codes.dtype == np.int8 and codes.shape == w.shape and scales.dtype == np.float32 and scales.shape == (48,)
    np.testing.assert_array_equal(scales, quant.to_fp16(np.abs(w).max(1) / 127))
    np.testing.assert_array_equal(np.abs(codes).max(1), 127)
    np.testing.assert_array_equal(codes, np.clip(np.rint(w / scales[:, None]), -127, 127))
    error = np.abs(views.Scaled(codes, scales).dense() - w)
    assert (error <= scales[:, None] / 2 * (1 + 1e-6)).all()
    assert np.abs(codes.astype(int)).max() <= 127                 # symmetric: −128 is never used


def test_int8_pc_scales_are_never_below_fp16s_smallest_normal():
    """A row of zeros, or of values below 127 · 2^-14 (subnormal scales, which the Neural Engine flushes to zero),
    takes the scale 2^-14; every code times its scale is then zero or a normal fp16 value."""
    w = np.zeros((4, 8), np.float32)
    w[1] = np.linspace(-1e-4, 1e-4, 8)              # max / 127 is below fp16's smallest normal
    w[2] = 1e-9                                      # max / 127 rounds to zero in fp16
    w[3] = np.linspace(-0.5, 0.5, 8)
    codes, scales = quant.scale_rows(w)
    np.testing.assert_array_equal(scales[:3], quant.FP16_MIN_NORMAL)
    np.testing.assert_array_equal(codes[0], 0)
    np.testing.assert_array_equal(codes[1], np.rint(w[1] / 2.0 ** -14))
    np.testing.assert_array_equal(codes[2], 0)
    assert scales[3] == quant.to_fp16(0.5 / 127)
    dense = views.Scaled(codes, scales).dense()
    assert ((dense == 0) | (np.abs(dense) >= quant.FP16_MIN_NORMAL)).all()


def test_int8_pc_does_not_depend_on_the_chunk():
    w = rng.standard_normal((100, 64)).astype(np.float32)
    whole = quant.scale_rows(w)
    for chunk in (1, 64 * 7, 64 * 100):
        for x, y in zip(whole, quant.scale_rows(w, chunk=chunk), strict=True):
            np.testing.assert_array_equal(x, y)


def test_int8_pc_refuses_what_it_cannot_scale():
    for bad, message in ((np.full((2, 3), np.inf, np.float32), "not finite"),
                         (np.array([[1.0, np.nan]], np.float32), "not finite"),
                         (np.zeros((3, 0), np.float32), "with columns"), (np.zeros(5, np.float32), "with columns"),
                         (np.array([[1e7, 1.0]], np.float32), "beyond fp16")):
        with pytest.raises(ValueError, match=message):
            quant.scale_rows(bad)


def test_an_affine_weight_is_scaled_from_the_matrix_it_stands_for():
    """An MLX 4-bit matrix scaled per row moves by under 1% of its largest value: int8 has 255 levels a row where the
    source has 16 a group."""
    codes = rng.integers(0, 2 ** 32, (32, 8), dtype=np.uint32)
    scales, biases = rng.uniform(0.01, 0.02, (32, 1)), rng.uniform(-0.1, 0.1, (32, 1))
    dense = quant.affine_to_dense(codes, scales, biases, 4, 64)
    q, s = quant.encode((codes, scales, biases), {"kind": "affine", "bits": 4, "group_size": 64}, "int8-pc")
    for x, y in zip((q, s), quant.scale_rows(dense), strict=True):
        np.testing.assert_array_equal(x, y)
    assert np.abs(views.Scaled(q, s).dense() - dense).max() < 0.01 * np.abs(dense).max()
    assert "int8-pc" in quant.ENCODINGS


def uneven(rows=64, cols=128):
    """A matrix whose rows span three decades, as neighbouring channels of a projection may."""
    return (rng.standard_normal((rows, cols)) * np.logspace(-3, 0, rows)[rng.permutation(rows)][:, None]).astype(
        np.float32)


def test_a_scale_per_row_keeps_small_rows_beside_large_ones():
    """Rows of very different sizes that share a table: with a scale each, every row keeps the resolution 16 entries
    give a normal distribution (a relative error of 11%, a scale costing nothing), where without one the small rows
    are lost. The scales are fp16, the largest in (½, 1], and the entries fp16."""
    w = uneven()
    plain, scaled = views.Palettized(*quant.palettize(w, 16)), views.Palettized(*quant.palettize_scaled(w, 16))
    error = [np.sqrt(((p.dense() - w) ** 2).sum(1) / (w ** 2).sum(1)) for p in (plain, scaled)]
    assert error[1].max() < 0.16 and error[0].max() > 0.9, [e.max() for e in error]
    assert scaled.scales.dtype == np.float32 and scaled.scales.shape == (64,) and 0.5 < scaled.scales.max() <= 1
    for held in (scaled.scales, scaled.tables):
        np.testing.assert_array_equal(held, quant.to_fp16(held))
    assert (scaled.scales >= quant.FP16_MIN_NORMAL).all()
    np.testing.assert_array_equal(scaled.dense(), scaled.entries() * scaled.scales[:, None])


def test_a_scale_per_row_costs_no_more_than_none_on_even_rows():
    w = rng.standard_normal((64, 256)).astype(np.float32)
    cost = [float(((views.Palettized(*f(w, 16)).dense() - w) ** 2).sum())
            for f in (quant.palettize, quant.palettize_scaled)]
    assert cost[1] <= cost[0]


def test_the_scaled_encoder_weighs_columns_by_importance_and_handles_zero_rows():
    """Columns of large inputs get the smaller error; a row of zeros is exactly zero, its scale being zero; an all-zero
    matrix encodes too."""
    w, importance = uneven(), np.ones(128)
    importance[:16] = 8.0
    w[5] = 0
    plain, weighted = (views.Palettized(*quant.palettize_scaled(w, 16, h)) for h in (None, importance))
    cost = [float(((p.dense() - w)[:, :16] ** 2).sum()) for p in (plain, weighted)]
    assert cost[1] < cost[0]
    assert weighted.scales[5] == 0 and not weighted.dense()[5].any()
    assert not views.Palettized(*quant.palettize_scaled(np.zeros((16, 8), np.float32), 16)).dense().any()


def test_the_scaled_encoder_does_not_depend_on_the_chunk():
    w = uneven()
    whole = quant.palettize_scaled(w, 16)
    for x, y in zip(whole, quant.palettize_scaled(w, 16, chunk=1), strict=True):
        np.testing.assert_array_equal(x, y)


def packed(codes, bits):
    """(O, I) unsigned codes as MLX packs them, the first in the lowest bits of each uint32."""
    per = 32 // bits
    q = codes.reshape(len(codes), -1, per).astype(np.uint32)
    return (q << (np.arange(per, dtype=np.uint32) * bits)).sum(-1, dtype=np.uint32)


@pytest.mark.parametrize("bits, target", [(2, "lut2-g16-pc"), (4, "lut4-g16-pc"), (8, "int8-pc")])
def test_a_weight_stored_with_a_scale_per_row_keeps_its_values(bits, target):
    """An affine weight whose groups all repeat their row's scale, its bias −2^(bits − 1) times it (how a checkpoint
    trained for symmetric codes per channel is stored), is encoded without error: the codes stay, and the tables take
    only a power of two from the scales. One group's scale moved, it is fit like any other."""
    half = 2 ** (bits - 1)
    codes = rng.integers(1, 2 * half, (32, 64))
    row = quant.to_fp16(rng.uniform(0.002, 0.2, 32).astype(np.float32))
    scales = np.repeat(row[:, None], 2, 1)
    source = {"kind": "affine", "bits": bits, "group_size": 32}
    make = views.Palettized if target.startswith("lut") else views.Scaled
    data = quant.encode((packed(codes, bits), scales, -half * scales), source, target)
    np.testing.assert_array_equal(make(*data).dense(), ((codes - half) * row[:, None]).astype(np.float32))
    if target.startswith("lut"):
        assert 0.5 < data[2].max() <= 1 and data[1].shape == (2, 2 ** bits) and data[0].max() < 2 ** bits
    moved = scales.copy()
    moved[3, 1] *= 2
    assert quant.per_channel(packed(codes, bits), moved, -half * moved, bits) is None
    dense = quant.affine_to_dense(packed(codes, bits), moved, -half * moved, bits, 32)
    assert np.abs(make(*quant.encode((packed(codes, bits), moved, -half * moved), source, target)).dense() -
                  dense).max() < (0.6 if bits == 2 else 0.2) * np.abs(dense).max()


def test_a_scale_fp16_cannot_hold_is_not_kept():
    """per_channel() takes only scales that fp16 holds as they are, and symmetric biases."""
    codes = packed(rng.integers(0, 16, (4, 32)), 4)
    scales = np.full((4, 1), 0.125, np.float32)
    assert quant.per_channel(codes, scales, -8 * scales, 4) is not None
    for s, b in ((np.full((4, 1), 0.1, np.float32), -8 * np.full((4, 1), 0.1, np.float32)),
                 (np.full((4, 1), 1e-6, np.float32), -8 * np.full((4, 1), 1e-6, np.float32)), (scales, -7 * scales)):
        assert quant.per_channel(codes, s, b, 4) is None


@pytest.mark.parametrize("bits, target", [(2, "lut2-g16-pc"), (4, "lut4-g16-pc"), (8, "int8-pc")])
def test_a_stored_row_of_scale_zero_stays_zero(bits, target):
    """Its codes stand for nothing, whatever they are; the other rows keep their values. (Codes of −128 have no
    symmetric int8 code: a weight that has them is scaled anew, within half a step.)"""
    codes = rng.integers(1, 2 ** bits, (16, 32))
    scales = np.full((16, 1), 0.25, np.float32)
    scales[3] = 0
    source = {"kind": "affine", "bits": bits, "group_size": 32}
    make = views.Scaled if bits == 8 else views.Palettized
    dense = make(*quant.encode((packed(codes, bits), scales, -2.0 ** (bits - 1) * scales), source, target)).dense()
    np.testing.assert_array_equal(dense, ((codes - 2 ** (bits - 1)) * scales).astype(np.float32))
    if bits == 8:
        codes[0, 0] = 0
        dense = make(*quant.encode((packed(codes, bits), scales, -128.0 * scales), source, target)).dense()
        assert np.abs(dense - (codes - 128) * scales).max() <= 0.5 * 0.25 * 128 / 127 * (1 + 1e-3)
        assert not dense[3].any()
