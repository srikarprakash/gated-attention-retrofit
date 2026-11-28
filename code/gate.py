"""Retrofitted gated attention (our contribution).

Qiu et al. (NeurIPS 2025) put a sigmoid gate on the SDPA output of every head
("G1" position) and train the model from scratch:

    Y = SDPA(Q, K, V)                       # [B, T, H*d]
    O = W_o ( Y * sigmoid(X W_g) )          # X = attention input (after pre-norm)

We add the same gate to an *already pretrained* model. To make the change
harmless at the start, the gate projection is zero-initialised with a large
bias b0 and the output is rescaled by c = 1 / sigmoid(b0):

    O = W_o ( c * Y * sigmoid(X W_g + b) ),   W_g = 0, b = b0  at init
      = W_o Y                                  (exactly the original model)

The gate is attached with forward hooks, so the original weight names stay
unchanged and a gated checkpoint loads on top of the base model.
"""
from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn


class AttnOutputGate(nn.Module):
    """Query-dependent sigmoid gate on the attention output of one layer."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int,
                 mode: str = "elementwise", init_bias: float = 3.0):
        super().__init__()
        if mode not in ("elementwise", "headwise"):
            raise ValueError(f"unknown gate mode {mode!r}")
        self.mode = mode
        self.num_heads = num_heads
        self.head_dim = head_dim
        out_dim = num_heads * head_dim if mode == "elementwise" else num_heads
        self.proj = nn.Linear(hidden_size, out_dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)
        # python float, so it never up-casts fp16 activations
        self.scale = 1.0 / (1.0 / (1.0 + math.exp(-init_bias)))
        self.enabled = True
        self._x = None            # attention input of the current forward pass
        self.reset_stats()

    # ---- statistics used by the evaluation (mean gate value, sparsity) ----
    def reset_stats(self):
        self.record = False
        self.stat_sum = 0.0
        self.stat_low = 0.0
        self.stat_n = 0

    def forward(self, attn_out: torch.Tensor) -> torch.Tensor:
        """attn_out: [B, T, H*d] (input of o_proj)."""
        x, self._x = self._x, None
        if x is None:
            raise RuntimeError("gate input was not captured; is the attention pre-hook registered?")
        # sigmoid and product in fp32: in bf16/fp16 sigmoid(b0) rounds, and that
        # error would compound over layers and break the exact no-op at init
        g = torch.sigmoid(self.proj(x).float()) * self.scale     # [B,T,H*d] or [B,T,H]
        if self.record:
            with torch.no_grad():
                gr = g / self.scale
                self.stat_sum += gr.sum().item()
                self.stat_low += (gr < 0.1).sum().item()
                self.stat_n += gr.numel()
        if self.mode == "headwise":
            shp = attn_out.shape
            out = attn_out.float().view(*shp[:-1], self.num_heads, self.head_dim) * g.unsqueeze(-1)
            out = out.view(shp)
        else:
            out = attn_out.float() * g
        return out.to(attn_out.dtype)


def _capture_attn_input(module, args, kwargs):
    hs = kwargs.get("hidden_states", None)
    if hs is None and args:
        hs = args[0]
    module.attn_gate._x = hs


def _gate_o_proj_input(gate: AttnOutputGate, o_proj, args):
    if not gate.enabled:
        gate._x = None
        return None
    return (gate(args[0]),) + tuple(args[1:])


def attention_modules(model: nn.Module):
    """Yield (name, module) for every self-attention block with q_proj/o_proj (Llama, Qwen, Mistral, ...)."""
    for name, m in model.named_modules():
        if hasattr(m, "q_proj") and hasattr(m, "o_proj") and isinstance(m.o_proj, nn.Linear):
            yield name, m


def retrofit_gates(model: nn.Module, mode: str = "elementwise", init_bias: float = 3.0):
    """Insert an AttnOutputGate into every attention block. Returns the list of gates."""
    cfg = model.config
    n_heads = cfg.num_attention_heads
    gates = []
    for _, attn in attention_modules(model):
        if hasattr(attn, "attn_gate"):
            raise RuntimeError("model already has gates")
        head_dim = attn.o_proj.in_features // n_heads
        w = attn.o_proj.weight
        gate = AttnOutputGate(cfg.hidden_size, n_heads, head_dim, mode, init_bias).to(w.device, w.dtype)
        attn.add_module("attn_gate", gate)
        attn.register_forward_pre_hook(_capture_attn_input, with_kwargs=True)
        attn.o_proj.register_forward_pre_hook(functools.partial(_gate_o_proj_input, gate))
        gates.append(gate)
    if not gates:
        raise RuntimeError("no attention modules with q_proj/o_proj found")
    return gates


def iter_gates(model: nn.Module):
    for m in model.modules():
        if isinstance(m, AttnOutputGate):
            yield m


def set_gates_enabled(model: nn.Module, enabled: bool):
    for g in iter_gates(model):
        g.enabled = enabled


def gate_parameters(model: nn.Module):
    return [p for g in iter_gates(model) for p in g.parameters()]
