"""Simulated (fake) quantization of all linear layers inside the transformer blocks.

Weights: symmetric round-to-nearest, per output channel (optionally in groups of input dims).
Activations: symmetric, dynamic, per-tensor -- the setting that massive activations break,
because one huge value sets the scale for every other value in the tensor.
"""
from __future__ import annotations

import torch
import torch.nn as nn

SETTINGS = {           # name: (weight_bits, act_bits, weight_group_size)
    "w8a8": (8, 8, None),
    "w6a6": (6, 6, None),
    "w4a16": (4, 16, 128),
}


def fake_quant_weight(w: torch.Tensor, bits: int, group: int | None) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    out_f, in_f = w.shape
    wf = w.float()
    if group and in_f % group == 0:
        wf = wf.view(out_f, in_f // group, group)
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = (wf / scale).round().clamp(-qmax - 1, qmax) * scale
    return q.view(out_f, in_f).to(w.dtype)


def fake_quant_act(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = x.detach().abs().amax().float().clamp(min=1e-8) / qmax
    return ((x.float() / scale).round().clamp(-qmax - 1, qmax) * scale).to(x.dtype)


def quant_linears(model: nn.Module):
    """Every nn.Linear except the LM head (also includes our gate projections)."""
    head = model.get_output_embeddings()
    return [m for m in model.modules() if isinstance(m, nn.Linear) and m is not head]


class Quantized:
    """Context manager: quantize in place on enter, restore exact weights on exit.

    torch.autocast keeps the fp16 copy of each fp32 weight it has cast, for as long as the autocast region lasts,
    so an in-place weight edit inside the region is invisible to later forwards. evaluate.py runs every suite in one
    region, so before this was cleared W4A16 gave exactly the fp16 result and W8A8 / W6A6 quantized activations only.
    The cache is cleared on enter (the quantized weights get cast) and on exit (the restored ones do)."""

    def __init__(self, model: nn.Module, w_bits: int, a_bits: int, group: int | None = None):
        self.model, self.w_bits, self.a_bits, self.group = model, w_bits, a_bits, group
        self.saved, self.handles = [], []

    def __enter__(self):
        for lin in quant_linears(self.model):
            if self.w_bits < 16:
                self.saved.append((lin, lin.weight.data.to("cpu", copy=True)))
                lin.weight.data.copy_(fake_quant_weight(lin.weight.data, self.w_bits, self.group))
            if self.a_bits < 16:
                bits = self.a_bits
                self.handles.append(lin.register_forward_pre_hook(
                    lambda m, args, bits=bits: (fake_quant_act(args[0], bits),) + tuple(args[1:])))
        torch.clear_autocast_cache()
        return self.model

    def __exit__(self, *exc):
        for lin, w in self.saved:
            lin.weight.data.copy_(w.to(lin.weight.device))
        for h in self.handles:
            h.remove()
        self.saved, self.handles = [], []
        torch.clear_autocast_cache()
        return False
