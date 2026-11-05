"""The MTP head of a qwen3_5 checkpoint, the `mtp` component's definition (ADR-042, step 2.8): mlx-vlm's
`Qwen3_5MTPDraftModel` forward pass (its `_forward_hidden`) built from mlx-lm's own modules, so that the tracer sees
the primitives it sees in the text component.

The head takes a token's embedding and a hidden state, norms each (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`),
joins and projects them (`fc`, 2D → D, no bias), runs one full-attention decoder layer with a KV cache of its own
(mlx-lm's `DecoderLayer`: gated attention with q and k norms and partial RoPE, then the MLP) and norms the result
(`norm`). At the main model's positions the hidden state is the main model's final-norm output (mlx-vlm's verifier
returns `self.model(...)`, which ends in the final norm); while drafting it is the head's own previous output. The
logits of a draft are the main model's LM head over the result, without the main model's final norm.

mlx-vlm's attention takes RoPE from position ids through an mRoPE class; for text the three sections share one
position, where mRoPE is the RoPE that mlx-lm's attention applies at its cache's offset (the parity test). The weights
are the `mtp.` tensors of the model's original release, sanitized as mlx-vlm does: the prefix dropped and +1 on the
zero-centered norm weights."""
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_5
from mlx_lm.models.base import create_attention_mask

PREFIX = "mtp."
NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight",
         "norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")   # zero-centered in the release


def layer_args(args):
    """The text arguments for the head's one layer: a full-attention layer (every layer is, at interval 1)."""
    return replace(args, num_hidden_layers=1, full_attention_interval=1)


class MTPHead(nn.Module):
    """The MTP head for `args` (mlx-lm's TextModelArgs of the checkpoint): `fc`, the two input norms, `layers` (one
    decoder layer) and `norm`, by mlx-vlm's parameter names."""

    def __init__(self, args):
        super().__init__()
        d, eps = args.hidden_size, args.rms_norm_eps
        self.fc = nn.Linear(2 * d, d, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(d, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(d, eps=eps)
        self.layers = [qwen3_5.DecoderLayer(layer_args(args), 0)]
        self.norm = nn.RMSNorm(d, eps=eps)

    def __call__(self, embeddings, hidden, cache=None, mask=None):
        """The head's output for (1, S, D) token embeddings and hidden states; `cache` its layer's KV cache (mlx-lm's
        protocol), `mask` mlx-lm's attention mask for it (made from the cache when not given)."""
        h = self.fc(mx.concatenate([self.pre_fc_norm_embedding(embeddings), self.pre_fc_norm_hidden(hidden)], axis=-1))
        if mask is None:
            mask = create_attention_mask(h, cache)
        h = self.layers[0](h, mask=mask, cache=cache)
        return self.norm(h)


def sanitize(weights):
    """The release's `mtp.` tensors as the head's parameters: the prefix dropped, +1 on the zero-centered norm weights
    (as mlx-vlm's drafter sanitizes them); ValueError for a tensor of another component or experts (MoE heads)."""
    out = {}
    for key, value in weights.items():
        if not key.startswith(PREFIX) or ".experts." in key:
            raise ValueError(f"{key} is not a dense MTP head tensor ({PREFIX}…)")
        name = key[len(PREFIX):]
        out[name] = value + 1.0 if name.endswith(NORMS) and value.ndim == 1 else value
    return out
