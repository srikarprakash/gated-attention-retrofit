"""Attention masks for sink-free training and streaming evaluation.

All masks are boolean [1, 1, T, T] tensors (True = may attend), which
transformers passes straight to SDPA. For eager attention use `to_additive`.
"""
from __future__ import annotations

import torch


def window_mask(T: int, window: int | None, n_sink: int = 0, device=None) -> torch.Tensor:
    """Causal mask where query i sees keys (i-window, i] plus the first `n_sink` keys.

    window=None gives the ordinary full causal mask.
    window=W, n_sink=0  -> pure sliding window ("window attention", no sink available)
    window=W, n_sink=4  -> StreamingLLM pattern (window + 4 attention-sink tokens)
    """
    i = torch.arange(T, device=device).unsqueeze(1)
    j = torch.arange(T, device=device).unsqueeze(0)
    m = j <= i
    if window is not None:
        keep = j > i - window
        if n_sink > 0:
            keep = keep | (j < n_sink)
        m = m & keep
    return m.view(1, 1, T, T)


def to_additive(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    out = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    return out.masked_fill(~mask, torch.finfo(dtype).min)


def prepare_mask(mask: torch.Tensor | None, model, dtype: torch.dtype):
    """Convert a boolean mask into what the model's attention backend expects."""
    if mask is None:
        return None
    if getattr(model.config, "_attn_implementation", "sdpa") == "eager":
        return to_additive(mask, dtype)
    return mask
