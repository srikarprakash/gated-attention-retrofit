"""fp16 overflow guard for models with massive activations.

SmolLM2-360M has "massive activations" of |h| ~ 2.2e4 (2.5e4 with window attention),
created by MLP down-projections. Under fp16 autocast the down_proj output can exceed
the fp16 maximum (65504) and become inf. We run the MLP in a scaled-down range:

    down_proj( act(gate_proj(x)) * up_proj(x / s) ) * s      (s = 16, product in fp32)

which is mathematically identical (up_proj/down_proj have no bias) but keeps every
fp16 intermediate 16x further from overflow. Applied by common.build_base to every model.
"""
from __future__ import annotations

import functools

import torch.nn as nn

SCALE = 16.0


def _pre_scale(s, module, args):
    return (args[0] / s,) + tuple(args[1:])


def _post_scale(s, module, args, out):
    return (out.float() * s).to(module.weight.dtype)


def make_fp16_safe(model: nn.Module, s: float = SCALE) -> int:
    """Register the scaling hooks on every gated MLP (Llama/Qwen/Mistral style). Returns #MLPs."""
    n = 0
    for mod in model.modules():
        up, down = getattr(mod, "up_proj", None), getattr(mod, "down_proj", None)
        if isinstance(up, nn.Linear) and isinstance(down, nn.Linear):
            if up.bias is not None or down.bias is not None:
                continue          # scaling trick needs bias-free projections
            up.register_forward_pre_hook(functools.partial(_pre_scale, s))
            down.register_forward_hook(functools.partial(_post_scale, s))
            n += 1
    return n
