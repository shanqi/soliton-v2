"""P7 `lower_attention` with P8's KV part (`readonly_io`): the full-attention blocks against the interpreter after P1–P6
(fp16 weights), for masks the host builds from the position: every real row's output and every cache column the host
keeps agree within fp32 tolerance."""
from collections import Counter

import numpy as np
import pytest

from soliton import interp, ir
from soliton.lower import attention, canonicalize, hoist, layout, raising
from soliton.lower import weights as P5

POSITION, REAL = 5, 13          # a prefill chunk of 16 holds 13 real rows


def lowered(module):
    return layout.run(P5.run(hoist.run(raising.run(canonicalize.run(module))), "fp16"))


def c1t(cache):
    """A standard (1, kvh, T, hd) cache as the host's (1, kvh·hd, 1, T) buffer."""
    _, kvh, t, hd = cache.shape
    return np.transpose(cache, (0, 1, 3, 2)).reshape(1, kvh * hd, 1, t)


def causal(S, T, p):
    keep = np.arange(T)[None, :] <= p + np.arange(S)[:, None]
    return np.where(keep, 0.0, -np.inf).astype(np.float32)[None, None]


@pytest.mark.parametrize("entry", ["decode", "prefill", "decode/hd256", "prefill/hd256", "decode/bf16",
                                   "prefill/bf16"])
def test_readonly_io_attention_matches_on_real_rows_and_kept_columns(traced, entry):
    module, _ = traced[entry]
    before = lowered(module)
    after = attention.run(before)
    assert ir.verify(after) == [], ir.verify(after)[:5]
    weights = P5.bind(before, traced["store" + entry[entry.index("/"):] if "/" in entry else "store"])
    rng = np.random.default_rng(0)
    template = next(t for t in before.templates if t.function == "block_full")
    f, g = before.function("block_full"), after.function("block_full")
    fv = f.value_map()
    S = fv[next(p.value for p in f.args if p.role == "hidden")].shape[3]
    T = fv[next(p.value for p in f.args if p.role == "mask")].shape[3]
    n = S if S == 1 else REAL
    caches = {p.role: (rng.standard_normal(fv[p.value].shape) * 0.5).astype(np.float32) for p in f.args if p.state}
    hidden = (rng.standard_normal(fv[f.args[0].value].shape) * 0.5).astype(np.float32)
    mine_in = {p.value: hidden if p.role == "hidden" else np.array(POSITION, np.int32) if p.role == "position" else
               causal(S, T, POSITION) if p.role == "mask" else caches[p.role] for p in f.args}
    theirs_in = {q.value: hidden if q.role == "hidden" else np.array(POSITION, np.int32) if q.role == "position" else
                 np.array([n], np.int32) if q.role == "lengths" else c1t(caches[q.role]) for q in g.args}
    for inst in template.instances:
        mine = interp.run(before, "block_full", mine_in, weights, instance=inst.name)
        theirs = interp.run(after, "block_full", theirs_in, weights, instance=inst.name)
        for p, q in zip(f.results, g.results, strict=True):
            a, b = mine[p.value], theirs[q.value]
            if p.state:
                a, b = c1t(a)[..., :POSITION + n], b[..., :POSITION + n]
            else:
                a, b = a[..., :n], b[..., :n]
            np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-4 * max(1.0, float(np.abs(a).max())),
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
