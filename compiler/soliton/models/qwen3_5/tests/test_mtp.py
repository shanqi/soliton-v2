"""Parity of the qwen3_5 MTP head (mtp.py), built from mlx-lm's modules, against its stock definition, mlx-vlm's
`Qwen3_5MTPDraftModel` (03-model-packages.md; ADR-042): in float32 on MLX's CPU stream (so no TF32), on the tiny
config's random weights and on the 27B release's own MTP weights when they are cached. Each run is a prefill over
several positions, an extend over a verify call's rows, then single-row draft steps, each model's KV cache carried
from call to call as mlx-vlm's drafter carries it (its position ids are its cache's offset); and the sanitized weights
are mlx-vlm's, tensor for tensor."""
import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import KVCache

from soliton.models.qwen3_5 import mtp

from .configs import real, tiny

drafters = pytest.importorskip("mlx_vlm.speculative.drafters.qwen3_5_mtp")
vlm_cache = pytest.importorskip("mlx_vlm.models.cache")

RELEASE = "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"    # step 2.5's source of the MTP weights
SHARD = "model-00018-of-00018.safetensors"                                # the shard that holds the `mtp.` tensors
CHUNKS = (6, 3, 1, 1)                                                     # prefill, extend, two draft steps


def stock_for(text, weights=None):
    """mlx-vlm's drafter for a text config: one MTP layer, the main model's embeddings shared; random weights (seeded)
    or the sanitized `weights`."""
    mx.random.seed(0)
    config = drafters.ModelConfig.from_dict({"text_config": {**text, "mtp_num_hidden_layers": 1,
                                                             "mtp_use_dedicated_embeddings": False}})
    model = drafters.Qwen3_5MTPDraftModel(config)
    if weights is not None:
        model.load_weights(list(weights.items()), strict=True)
    model.set_dtype(mx.float32)
    return model


def head_for(text, stock):
    head = mtp.MTPHead(qwen3_5.TextModelArgs.from_dict(text))
    head.load_weights(list(tree_flatten(stock.parameters())), strict=True)
    return head


def outputs(stock, head, dims, seed=0):
    """[(mlx-vlm's output, the head's)] for each call of CHUNKS on random embeddings and hidden states."""
    rng = np.random.default_rng(seed)
    stock_cache, head_cache, offset, out = vlm_cache.KVCache(), KVCache(), 0, []
    for rows in CHUNKS:
        embeddings, hidden = (mx.array((rng.standard_normal((1, rows, dims)) * 0.5).astype(np.float32))
                              for _ in range(2))
        positions = mx.arange(offset, offset + rows)[None, :]
        want = stock._forward_hidden(embeddings, hidden, [stock_cache], positions)
        got = head(embeddings, hidden, cache=head_cache)
        out.append((np.array(want), np.array(got)))
        offset += rows
    return out


def assert_parity(pairs, tolerance=1e-5):
    for i, (want, got) in enumerate(pairs):
        assert got.shape == want.shape, i
        err = float(np.abs(got - want).max() / np.abs(want).max())
        assert err <= tolerance, f"call {i} ({CHUNKS[i]} rows): {err:.2e}"


def test_the_head_is_mlx_vlms_on_the_tiny_config():
    """Within 1e-5 of each call's largest value (the two RoPE paths sum in their own orders)."""
    text = tiny()["text_config"]
    with mx.stream(mx.cpu):
        stock = stock_for(text)
        assert_parity(outputs(stock, head_for(text, stock), text["hidden_size"]))


def test_the_head_has_one_full_attention_layer_with_mlx_vlms_parameter_names():
    text = tiny()["text_config"]
    head = mtp.MTPHead(qwen3_5.TextModelArgs.from_dict(text))
    assert not head.layers[0].is_linear and len(head.layers) == 1
    stock = stock_for(text)
    assert {k: v.shape for k, v in tree_flatten(head.parameters())} == \
        {k: v.shape for k, v in tree_flatten(stock.parameters())}


def test_sanitize_drops_the_prefix_and_adds_one_to_the_zero_centered_norms():
    weights = {"mtp.fc.weight": mx.ones((2, 4)), "mtp.norm.weight": mx.zeros((2,)),
               "mtp.pre_fc_norm_hidden.weight": mx.zeros((2,)), "mtp.layers.0.self_attn.q_norm.weight": mx.zeros((2,)),
               "mtp.layers.0.mlp.down_proj.weight": mx.zeros((2, 2))}
    out = mtp.sanitize(weights)
    assert sorted(out) == ["fc.weight", "layers.0.mlp.down_proj.weight", "layers.0.self_attn.q_norm.weight",
                           "norm.weight", "pre_fc_norm_hidden.weight"]
    assert float(out["norm.weight"].sum()) == 2.0 and float(out["layers.0.mlp.down_proj.weight"].sum()) == 0.0
    with pytest.raises(ValueError, match="not a dense MTP head tensor"):
        mtp.sanitize({"lm_head.weight": mx.zeros((2, 2))})


def release_weights():
    from soliton.cli import checkpoint_directory

    try:
        directory = checkpoint_directory(RELEASE)
    except FileNotFoundError:
        pytest.skip(f"{RELEASE} is not in the local cache")
    if not (directory / SHARD).is_file():
        pytest.skip(f"the cached {RELEASE} holds no {SHARD}")
    return {k: v for k, v in mx.load(str(directory / SHARD)).items() if k.startswith(mtp.PREFIX)}


def test_the_head_is_mlx_vlms_on_the_27b_releases_weights():
    """The release's 15 `mtp.` tensors sanitized as mlx-vlm sanitizes them, then the same calls at the 27B's widths,
    within 1e-5 of each call's largest value."""
    raw = release_weights()
    text = real("qwen3.8-27b-4bit")["text_config"]
    with mx.stream(mx.cpu):
        stock = stock_for(text)
        theirs = stock.sanitize(dict(raw))
        ours = mtp.sanitize(dict(raw))
        assert len(raw) == 15 and sorted(ours) == sorted(theirs)
        assert all(mx.array_equal(ours[k], theirs[k]).item() for k in ours)
        stock = stock_for(text, ours)
        assert_parity(outputs(stock, head_for(text, stock), text["hidden_size"]))
