"""Model loading helpers shared by train.py and evaluate.py."""
from __future__ import annotations

import json
import os

import torch

from gate import retrofit_gates
from numerics import make_fp16_safe

TINY = "tiny-random"   # small random Llama used by the offline self-test


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_base(model_id: str, dtype=torch.float32, attn: str = "sdpa", device="cpu"):
    """Load the pretrained base model (no gates)."""
    if model_id == TINY:
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=2048, tie_word_embeddings=True,
                          attn_implementation=attn)
        with torch.random.fork_rng():
            torch.manual_seed(1234)      # same weights every time (teacher == student at init)
            model = LlamaForCausalLM(cfg)
        model = model.to(dtype)
    elif model_id.startswith("random:"):
        # "random:<hf id>:<layers>" = real architecture, random weights, fewer layers (memory tests)
        from transformers import AutoConfig, AutoModelForCausalLM
        _, hf_id, n_layers = model_id.split(":")
        cfg = AutoConfig.from_pretrained(hf_id)
        cfg.num_hidden_layers = int(n_layers)
        with torch.random.fork_rng():
            torch.manual_seed(1234)
            model = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn).to(dtype)
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation=attn)
    model.config.use_cache = False
    make_fp16_safe(model)        # massive activations would overflow fp16 otherwise (see numerics.py)
    return model.to(device)


def load_tokenizer(model_id: str):
    if model_id == TINY:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def save_checkpoint(model, out_dir: str, meta: dict):
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()}
    torch.save(sd, os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_model(model_id: str | None = None, ckpt: str | None = None, dtype=torch.float32,
               attn: str = "sdpa", device="cpu"):
    """Base model, or base model + gates + fine-tuned weights from a checkpoint dir."""
    meta = {"gate": "none"}
    if ckpt:
        with open(os.path.join(ckpt, "config.json")) as f:
            meta = json.load(f)
        model_id = model_id or meta["model_id"]
    model = build_base(model_id, dtype=dtype, attn=attn, device=device)
    if meta.get("gate", "none") != "none":
        retrofit_gates(model, mode=meta["gate"], init_bias=meta["init_bias"])
    if ckpt:
        sd = torch.load(os.path.join(ckpt, "model.pt"), map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "rotary" not in k]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        model.to(device=device, dtype=dtype)
    return model, meta
