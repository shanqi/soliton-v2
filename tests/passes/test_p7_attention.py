"""P7 `lower_attention` with P8's KV part (`readonly_io`): the full-attention blocks against the interpreter after P1–P6
(fp16 weights), for masks the host builds from the position: every real row's output and every cache column the host
keeps agree within fp32 tolerance."""
from collections import Counter

import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import attention, canonicalize, hoist, layout, raising
from soliton.lower import weights as P5

CASES = [("decode", p, 1) for p in (0, 1, 5, 31)] + [("prefill", p, n) for p in (0, 1, 5, 16) for n in (1, 13, 16)]


def lowered(module):
    return layout.run(P5.run(hoist.run(raising.run(canonicalize.run(module))), "fp16"))


def c1t(cache):
    """A standard (1, kvh, T, hd) cache as the host's (1, kvh·hd, 1, T) buffer."""
    _, kvh, t, hd = cache.shape
    return np.transpose(cache, (0, 1, 3, 2)).reshape(1, kvh * hd, 1, t)


def causal(S, T, p):
    keep = np.arange(T)[None, :] <= p + np.arange(S)[:, None]
    return np.where(keep, 0.0, -np.inf).astype(np.float32)[None, None]


@pytest.mark.parametrize("variant", ["", "/hd256", "/bf16"])
@pytest.mark.parametrize("entry, position, n", CASES)
def test_readonly_io_attention_matches_on_real_rows_and_kept_columns(traced, variant, entry, position, n):
    """Every real row's output and every cache column below offset + n agree with the traced graph (masks built from
    the position); every column from offset + n on is the cache as it came in: padded K/V are never written."""
    module, _ = traced[entry + variant]
    before = lowered(module)
    after = attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + variant])
    rng = np.random.default_rng(position * 31 + n)
    f, g = before.function("block_full"), after.function("block_full")
    fv = f.value_map()
    S = fv[next(p.value for p in f.args if p.role == "hidden")].shape[3]
    T = fv[next(p.value for p in f.args if p.role == "mask")].shape[3]
    caches = {p.role: (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args if p.state}
    hidden = (rng.standard_normal(fv[f.args[0].value].shape) * 0.5).astype(np.float32)
    mine_in = {p.value: hidden if p.role == "hidden" else np.array(position, np.int32) if p.role == "position" else
               causal(S, T, position) if p.role == "mask" else caches[p.role] for p in f.args}
    theirs_in = {q.value: hidden if q.role == "hidden" else np.array(position, np.int32) if q.role == "position" else
                 np.array([n], np.int32) if q.role == "lengths" else c1t(caches[q.role]) for q in g.args}
    template = next(t for t in before.templates if t.function == "block_full")
    for inst in template.instances:
        mine = interp.run(before, "block_full", mine_in, weights, instance=inst.name)
        theirs = interp.run(after, "block_full", theirs_in, weights, instance=inst.name)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], theirs[q.value]
            if p.state:
                np.testing.assert_array_equal(b[..., position + n:], c1t(caches[p.role[:-4]])[..., position + n:],
                                              err_msg=f"{inst.name} {p.role}: a padded or later column was written")
                a, b = c1t(a)[..., :position + n], b[..., :position + n]
            else:
                a, b = a[..., :n], b[..., :n]
            np.testing.assert_allclose(b, a, rtol=0, atol=2e-5 * max(1.0, float(np.abs(a).max())),
                                       err_msg=f"{inst.name} {p.role}")


def test_the_cache_is_a_host_buffer_read_in_place(traced):
    after = attention.run(lowered(traced["prefill"][0]))
    f = after.function("block_full")
    kinds = Counter(op.kind for op in f.ops)
    assert "soliton.attention" not in kinds and "soliton.kv_write" not in kinds
    assert kinds["host.make_mask"] == 1 and kinds["host.kv_store"] == 2 and kinds["ne.matmul"] == 4
    assert [p.role for p in f.args] == ["hidden", "position", "lengths", "kv_k", "kv_v"]
    shapes = {s.name: s.shape for s in after.states if s.kind == "kv"}
    assert set(shapes.values()) == {(1, 2 * 64, 1, 32)}, shapes


def test_a_cache_something_else_reads_keeps_its_attention(traced):
    """P7 drops the KV write; when anything but the attention reads the written cache, the block keeps its op."""
    before = lowered(traced["decode"][0])
    f = before.function("block_full")
    write = next(op for op in f.ops if op.kind == "soliton.kv_write")
    f.results = [*f.results, ir.Port(write.results[0], "probe")]
    after = attention.run(before)
    assert "soliton.attention" in Counter(op.kind for op in after.function("block_full").ops)
    assert ir.verify(after) == []


def test_new_state_shapes_follow_each_template_s_own_blocks():
    """Two templates whose states share a name: only the blocks of the one that changed take the new shape."""
    from soliton.lower.rewrite import restated

    states = [ir.StateDecl(f"conv[{i}]", "conv", (1, 3, 8), "fp32", "fixed", "overwrite") for i in range(3)]
    templates = [ir.Template("a", "sha256:" + "0" * 64, "block_a", [], [ir.Instance("layer0", {}),
                                                                       ir.Instance("layer2", {})]),
                 ir.Template("b", "sha256:" + "1" * 64, "block_b", [], [ir.Instance("layer1", {})])]
    module = ir.Module("lowered", {}, [], [], states, templates)
    shapes = {s.name: s.shape for s in restated(module, {"block_a": {"conv[0]": (1, 4, 1, 8)}})}
    assert shapes == {"conv[0]": (1, 4, 1, 8), "conv[1]": (1, 3, 8), "conv[2]": (1, 4, 1, 8)}



def test_a_derived_state_name_must_be_declared():
    from soliton.lower.rewrite import restated

    states = [ir.StateDecl("conv[0]", "conv", (1, 3, 8), "fp32", "fixed", "overwrite")]
    templates = [ir.Template("a", "sha256:" + "0" * 64, "block_a", [], [ir.Instance("layer0", {}),
                                                                       ir.Instance("layer5", {})])]
    with pytest.raises(ValueError, match="no state declarations for conv\\[5\\]"):
        restated(ir.Module("lowered", {}, [], [], states, templates), {"block_a": {"conv[0]": (1, 4, 1, 8)}})
