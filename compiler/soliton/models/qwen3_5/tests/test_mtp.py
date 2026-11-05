"""Parity of the qwen3_5 MTP head (mtp.py), built from mlx-lm's modules, against its stock definition, mlx-vlm's
`Qwen3_5MTPDraftModel` (03-model-packages.md; ADR-042): in float32 on MLX's CPU stream (so no TF32), on the tiny
config's random weights, on a tiny drafter checkpoint, and, when they are cached, on the 27B drafter checkpoint the
component is authored from (ADR-045) and on the release's own MTP weights. Each run is a prefill over several
positions, an extend over a verify call's rows, then single-row draft steps, each model's KV cache carried from call to
call as mlx-vlm's drafter carries it (its position ids are its cache's offset); and the head's weights are mlx-vlm's,
tensor for tensor, whether sanitized from the release or loaded from a drafter checkpoint by mlx-vlm's own loader."""
import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import KVCache

from soliton.models.qwen3_5 import mtp

from .configs import real, tiny, write_tiny_drafter

drafters = pytest.importorskip("mlx_vlm.speculative.drafters.qwen3_5_mtp")
loaders = pytest.importorskip("mlx_vlm.speculative.drafters")

RELEASE = "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"    # the model's release
SHARD = "model-00018-of-00018.safetensors"                                # the shard that holds the `mtp.` tensors
DRAFTER = "mlx-community/Qwen3.8-27B-MTP-4bit@b643c01b6d3b094e325edb6ebd832e16c486c575"  # the component's source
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


VOCAB = 256          # the stand-in main model's vocabulary


def stand_in(dims):
    """The main model as mlx-vlm's drafter reads it, its embedding table and LM head alone (random, seeded)."""
    mx.random.seed(2)
    model = types.SimpleNamespace(embed_tokens=nn.Embedding(VOCAB, dims))
    return types.SimpleNamespace(language_model=types.SimpleNamespace(
        model=model, lm_head=nn.Linear(dims, VOCAB, bias=False), args=types.SimpleNamespace(tie_word_embeddings=False)))


def outputs(stock, head, dims, seed=0):
    """[(mlx-vlm's logits, the head's)] for each call of CHUNKS over random tokens and hidden states, through a
    stand-in main model's embedding and LM head: mlx-vlm's teacher-forced pass over all the rows at once (its public
    `training_logits`, positions from 1), the head's in CHUNKS calls with its KV cache carried (positions from 0, its
    cache's offset). RoPE turns a shift of every position into the same attention, so the two agree."""
    rng = np.random.default_rng(seed)
    n, main = sum(CHUNKS), stand_in(dims)
    tokens = mx.array(rng.integers(0, VOCAB, (1, n)), mx.int32)
    hidden = mx.array((rng.standard_normal((1, n, dims)) * 0.5).astype(np.float32))
    want = stock.training_logits(tokens, hidden, mx.ones((1, n), mx.int32), main)
    embeddings, cache, rows, at = main.language_model.model.embed_tokens(tokens), KVCache(), [], 0
    for size in CHUNKS:
        rows.append(head(embeddings[:, at:at + size], hidden[:, at:at + size], cache=cache))
        at += size
    got = main.language_model.lm_head(mx.concatenate(rows, axis=1))
    starts = np.cumsum((0, *CHUNKS))
    return [(np.array(want[:, a:b]), np.array(got[:, a:b])) for a, b in zip(starts, starts[1:], strict=False)]


def assert_parity(pairs, tolerance=1e-5):
    assert len(pairs) == len(CHUNKS)
    for i, (want, got) in enumerate(pairs):
        assert got.shape == want.shape, i
        err = float(np.abs(got - want).max() / np.abs(want).max())
        assert err <= tolerance, f"call {i} ({CHUNKS[i]} rows): {err:.2e}"


def test_the_head_is_mlx_vlms_on_the_tiny_config():
    """Within 1e-5 of each call's largest logit (the two RoPE paths sum in their own orders, at shifted
    positions)."""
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


def test_a_drafter_checkpoints_tensors_are_the_heads_already():
    """mlx_vlm.convert shifted the norms when it split the head: sanitize leaves them, as mlx-vlm's does."""
    weights = {"fc.weight": mx.ones((2, 4)), "norm.weight": mx.full((2,), 1.5)}
    out = mtp.sanitize(weights)
    assert sorted(out) == ["fc.weight", "norm.weight"] and float(out["norm.weight"].sum()) == 3.0
    stock = drafters.Qwen3_5MTPDraftModel.sanitize(None, dict(weights))
    assert all(mx.array_equal(out[k], stock[k]).item() for k in out)
    with pytest.raises(ValueError, match="mix the release's layout"):
        mtp.sanitize({"fc.weight": mx.ones((2, 4)), "mtp.norm.weight": mx.zeros((2,))})
    with pytest.raises(ValueError, match="not a dense MTP head tensor"):
        mtp.sanitize({"layers.0.mlp.experts.gate_up_proj": mx.zeros((2, 2))})


def assert_same_weights(head, stock):
    ours, theirs = dict(tree_flatten(head.parameters())), dict(tree_flatten(stock.parameters()))
    assert sorted(ours) == sorted(theirs)
    assert all(ours[k].dtype == theirs[k].dtype and mx.array_equal(ours[k], theirs[k]).item() for k in ours)


def test_the_head_is_mlx_vlms_on_a_tiny_drafter_checkpoint(tmp_path):
    """A quantized drafter checkpoint as mlx_vlm.convert writes one: mtp.load and mlx-vlm's own loader read the same
    tensors, and the head computes what mlx-vlm's drafter computes, within 1e-5."""
    directory = write_tiny_drafter(tmp_path)
    with mx.stream(mx.cpu):
        stock, kind = loaders.load_drafter(str(directory))
        head = mtp.load(directory)
        assert kind == "mtp"
        assert_same_weights(head, stock)
        stock.set_dtype(mx.float32)
        head.set_dtype(mx.float32)
        assert_parity(outputs(stock, head, tiny()["text_config"]["hidden_size"]))


def cached(ref):
    from soliton.cli import checkpoint_directory

    try:
        return checkpoint_directory(ref)
    except FileNotFoundError:
        pytest.skip(f"{ref} is not in the local cache")


def test_the_head_is_mlx_vlms_on_the_27b_drafter_checkpoint():
    """The 27B drafter checkpoint the component is authored from: its 31 tensors as mlx-vlm's loader reads them, bit
    for bit, and the same calls at the 27B's widths within 1e-5 of each call's largest value."""
    directory = cached(DRAFTER)
    with mx.stream(mx.cpu):
        stock, _ = loaders.load_drafter(str(directory))
        head = mtp.load(directory)
        assert_same_weights(head, stock)
        assert len(tree_flatten(head.parameters())) == 31
        stock.set_dtype(mx.float32)
        head.set_dtype(mx.float32)
        assert_parity(outputs(stock, head, real("qwen3.8-27b-4bit")["text_config"]["hidden_size"]))


def release_weights():
    directory = cached(RELEASE)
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
