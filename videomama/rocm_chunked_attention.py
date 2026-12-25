# rocm_chunked_attention.py
"""
Memory-bounded UNet attention for AMD (ROCm) GPUs.

PyTorch has no fused SDPA kernels for some AMD architectures (and keeps them
switched off by default on others). There it falls back to the math backend,
which builds the whole score matrix and can need well over 100 GB for VideoMaMa.

Each attention call is routed separately:
  - fused kernel available: plain SDPA, the same as without this module
  - otherwise: SDPA on slices small enough to fit in memory

The pipeline only uses this on ROCm. Set SAMMIE_VIDEOMAMA_CHUNKED=0 to disable slicing.
"""

import os

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0

# Largest score matrix (batch * heads * queries * keys) handed to one SDPA call.
MAX_SCORES = 24 * 1024**2

# An AOTriton issue reports unwritten output on gfx12 above this batch size.
MAX_FUSED_BATCH = 65536

_reported = set()


def _fused_available(q, k, v):
    """Ask PyTorch whether it has a fused kernel for this GPU and these tensors."""
    try:
        from torch.backends.cuda import (SDPAParams, can_use_efficient_attention,
                                         can_use_flash_attention)
        params = SDPAParams(q, k, v, None, 0.0, False, False)
        return can_use_flash_attention(params) or can_use_efficient_attention(params)
    except Exception:
        return False  # slicing is the safe choice


def _report(path):
    if path not in _reported:
        _reported.add(path)
        print(f"VideoMaMa ROCm: using {path} attention")


def _attention(q, k, v):
    """SDPA for (batch, heads, tokens, dim) tensors, without mask or dropout."""
    batch, heads, num_q, _ = q.shape
    num_k = k.shape[2]

    if os.getenv("SAMMIE_VIDEOMAMA_CHUNKED", "1") == "0":
        return F.scaled_dot_product_attention(q, k, v)

    if batch <= MAX_FUSED_BATCH and _fused_available(q, k, v):
        _report("fused")
        return F.scaled_dot_product_attention(q, k, v)

    scores_per_item = heads * num_q * num_k
    if batch * scores_per_item <= MAX_SCORES:
        return F.scaled_dot_product_attention(q, k, v)

    _report("chunked")
    if scores_per_item <= MAX_SCORES:
        # Many small problems (temporal attention): slice the batch.
        batch_step = min(MAX_SCORES // scores_per_item, MAX_FUSED_BATCH)
        query_step = num_q
    else:
        # Few large problems (spatial attention): slice the queries.
        batch_step = 1
        query_step = max(1, MAX_SCORES // (heads * num_k))

    out = torch.empty_like(q)
    for b in range(0, batch, batch_step):
        batches = slice(b, b + batch_step)
        for t in range(0, num_q, query_step):
            queries = slice(t, t + query_step)
            out[batches, :, queries] = F.scaled_dot_product_attention(
                q[batches, :, queries], k[batches], v[batches])
    return out


class ROCmChunkedAttnProcessor:
    """AttnProcessor2_0 for the SVD UNet, with the attention call routed above."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None):
        # The SVD UNet uses neither of these. Leave such calls to diffusers.
        if attention_mask is not None or hidden_states.ndim != 3:
            return AttnProcessor2_0()(attn, hidden_states, encoder_hidden_states,
                                      attention_mask, temb)

        residual = hidden_states
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if encoder_hidden_states is not None and attn.norm_cross:
            context = attn.norm_encoder_hidden_states(context)

        batch = hidden_states.shape[0]

        def split_heads(x):
            return x.view(batch, -1, attn.heads, x.shape[-1] // attn.heads).transpose(1, 2)

        q = split_heads(attn.to_q(hidden_states))
        k = split_heads(attn.to_k(context))
        v = split_heads(attn.to_v(context))
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)

        out = _attention(q, k, v).transpose(1, 2).reshape(batch, -1, q.shape[1] * q.shape[3])
        out = attn.to_out[1](attn.to_out[0](out.to(q.dtype)))

        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor
