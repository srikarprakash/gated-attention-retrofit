"""Offline self-test on a tiny random Llama (no downloads). Run: python selftest.py [--device cuda]"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import torch

from common import TINY, build_base, load_model
from gate import gate_parameters, iter_gates, retrofit_gates, set_gates_enabled
from masks import to_additive, window_mask
from quant import Quantized


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok -", msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    dev = torch.device(ap.parse_args().device)
    x = torch.randint(0, 256, (2, 96), device=dev)

    print("1. gate is an exact no-op at initialisation")
    for mode in ["elementwise", "headwise"]:
        base = build_base(TINY, torch.float32, device=dev).eval()
        ref = base(input_ids=x).logits
        gates = retrofit_gates(base, mode=mode, init_bias=3.0)
        out = base(input_ids=x).logits
        check(torch.allclose(ref, out, atol=1e-5), f"{mode}: logits unchanged (max diff {(ref - out).abs().max():.2e})")
        n = sum(p.numel() for p in gate_parameters(base))
        exp = 4 * (64 * 64 + 64) if mode == "elementwise" else 4 * (64 * 4 + 4)
        check(n == exp, f"{mode}: {n} gate params")
        # a closed gate must change the output; disabling gates must restore it
        for g in gates:
            torch.nn.init.constant_(g.proj.bias, -20.0)
        closed = base(input_ids=x).logits
        check((closed - ref).abs().max() > 1e-3, f"{mode}: closed gates change the output")
        set_gates_enabled(base, False)
        check(torch.allclose(base(input_ids=x).logits, ref, atol=1e-5), f"{mode}: disabled gates == base model")

    print("2. masks")
    m = window_mask(8, 3, 0)[0, 0]
    check(m[7].tolist() == [False] * 5 + [True] * 3, "window row")
    m = window_mask(8, 3, 2)[0, 0]
    check(m[7].tolist() == [True, True, False, False, False, True, True, True], "window+sink row")
    base = build_base(TINY, torch.float32, device=dev).eval()
    full_none = base(input_ids=x).logits
    full_mask = base(input_ids=x, attention_mask=window_mask(96, None, 0, dev)).logits
    check(torch.allclose(full_none, full_mask, atol=1e-5), "explicit 4D causal mask == default causal")
    wm = window_mask(96, 16, 0, dev)
    sdpa_out = base(input_ids=x, attention_mask=wm).logits
    base.set_attn_implementation("eager")
    eager_out = base(input_ids=x, attention_mask=to_additive(wm, torch.float32)).logits
    base.set_attn_implementation("sdpa")
    check(torch.allclose(sdpa_out, eager_out, atol=1e-4), "window mask: sdpa(bool) == eager(additive)")
    check((sdpa_out - full_none)[:, 20:].abs().max() > 1e-3, "window mask changes late positions")
    check(torch.allclose(sdpa_out[:, :16], full_none[:, :16], atol=1e-5), "window mask leaves first W positions")

    print("2b. fp16 overflow guard does not change the model")
    import copy
    from transformers import LlamaConfig, LlamaForCausalLM
    import numerics
    cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")
    torch.manual_seed(0)
    raw = LlamaForCausalLM(cfg).to(dev).eval()
    safe = copy.deepcopy(raw)
    check(numerics.make_fp16_safe(safe) == 2, "hooks on both MLPs")
    with torch.no_grad():
        check(torch.allclose(raw(input_ids=x).logits, safe(input_ids=x).logits, atol=1e-5), "fp32 output unchanged")
        if dev.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                a, b2 = raw(input_ids=x).logits.float(), safe(input_ids=x).logits.float()
            check(torch.allclose(a, b2, atol=1e-2), "fp16-autocast output unchanged")

    print("3. quantization context restores weights")
    with Quantized(base, 4, 8, None):
        q_out = base(input_ids=x).logits
    check((q_out - full_none).abs().max() > 1e-4, "quantized output differs")
    check(torch.allclose(base(input_ids=x).logits, full_none, atol=1e-6), "weights restored after exit")
    # evaluate.py runs every suite inside ONE autocast region, whose weight-cast cache once hid the quantized
    # weights (W4A16 came out exactly equal to fp16). Same setup here: weight-only quantization must still show.
    amp_dtype = torch.float16 if dev.type == "cuda" else torch.bfloat16
    with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype):
        amp_ref = base(input_ids=x).logits.float()  # fills the cast cache with the original weights
        with Quantized(base, 4, 16, 32):
            amp_q = base(input_ids=x).logits.float()
        amp_back = base(input_ids=x).logits.float()
    check((amp_q - amp_ref).abs().max() > 1e-3, "weight-only (W4A16) quantization shows inside one autocast region")
    check(torch.allclose(amp_back, amp_ref, atol=1e-4), "autocast output restored after exit")

    print("4. memory-light KD loss and gradient checkpointing are exact")
    import train
    torch.manual_seed(0)
    s = torch.randn(2, 40, 300, device=dev, requires_grad=True)
    t = torch.randn(2, 40, 300, device=dev)
    ref = train.kd_loss(s, t, chunk=17)
    ref.backward()
    val, _, grad = train.kd_value_and_grad(s, t, chunk=13)
    check(torch.allclose(val, ref.detach(), atol=1e-5), f"KL value matches autograd ({val.item():.5f})")
    check(torch.allclose(grad, s.grad, atol=1e-7, rtol=1e-4), "closed-form gradient == autograd gradient")
    # KL + 0.5 * next-token CE
    ids = torch.randint(0, 300, (2, 40), device=dev)
    s.grad = None
    ce_ref = torch.nn.functional.cross_entropy(s[:, :-1].reshape(-1, 300), ids[:, 1:].reshape(-1))
    (train.kd_loss(s, t) + 0.5 * ce_ref).backward()
    kl2, ce2, grad2 = train.kd_value_and_grad(s, t, chunk=13, targets=train.next_token_targets(ids), ce_weight=0.5)
    check(torch.allclose(ce2, ce_ref.detach(), atol=1e-5), f"CE value matches autograd ({ce2.item():.4f})")
    check(torch.allclose(grad2, s.grad, atol=1e-7, rtol=1e-4), "closed-form KL+CE gradient == autograd gradient")
    grads = []
    for ckpt in [False, True]:
        m = build_base(TINY, torch.float32, device=dev)
        retrofit_gates(m, "elementwise", 3.0)
        if ckpt:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.train()
        teach = build_base(TINY, torch.float32, device=dev).eval()
        with torch.no_grad():
            tl = teach(input_ids=x).logits
        torch.manual_seed(42)                                  # same perturbation in both runs
        for gte in iter_gates(m):
            torch.nn.init.normal_(gte.proj.weight, std=0.05)
        sl = m(input_ids=x, attention_mask=window_mask(96, 16, 0, dev)).logits
        _, _, gr = train.kd_value_and_grad(sl, tl)
        sl.backward(gr)
        grads.append(torch.cat([p.grad.flatten() for p in gate_parameters(m)]))
    check(grads[0].abs().max() > 0, "gate gradients are non-zero")
    check(torch.allclose(grads[0], grads[1], atol=1e-7, rtol=1e-4), "gate gradients identical with checkpointing")

    print("5. training runs, gates learn, checkpoint round-trips")
    tmp = tempfile.mkdtemp()
    try:
        out = os.path.join(tmp, "gate_sf")
        train.main(["--model", TINY, "--out", out, "--gate", "elementwise", "--sinkfree_prob", "0.5",
                    "--windows", "16,32", "--tokens", str(64 * 2 * 2 * 6), "--seq_len", "64",
                    "--micro_bs", "2", "--accum", "2", "--warmup", "2", "--lr", "1e-3", "--gate_lr", "1e-2",
                    "--data", "synthetic", "--device", str(dev), "--log_every", "2",
                    "--eval_after", "--eval_quick"])
        log = [json.loads(l) for l in open(os.path.join(out, "train_log.jsonl"))]
        check(len(log) >= 2 and all(r["loss"] == r["loss"] for r in log), f"{len(log)} log rows, finite loss")
        check(abs(log[-1]["gate_bias_mean"] - 3.0) > 1e-4, "gate biases moved during training")
        model, meta = load_model(ckpt=out, dtype=torch.float32, device=dev)
        check(meta["gate"] == "elementwise" and len(list(iter_gates(model))) == 4, "checkpoint reloads with gates")
        res = json.load(open(os.path.join(out, "results.json")))
        for k in ["ppl_wikitext", "sinks", "massive", "streaming", "quant"]:
            check(k in res, f"results has {k}")
        check("gate_mean_per_layer" in res["sinks"], "gate statistics recorded")
        check(set(res["streaming"]) >= {"full", "window", "window+sink"}, "three streaming modes")

        out2 = os.path.join(tmp, "nogate")
        train.main(["--model", TINY, "--out", out2, "--gate", "none", "--sinkfree_prob", "1.0",
                    "--windows", "16", "--tokens", str(64 * 2 * 2 * 2), "--seq_len", "64",
                    "--micro_bs", "2", "--accum", "2", "--warmup", "1",
                    "--data", "synthetic", "--device", str(dev), "--log_every", "1"])
        model2, meta2 = load_model(ckpt=out2, dtype=torch.float32, device=dev)
        check(meta2["gate"] == "none" and not list(iter_gates(model2)), "no-gate control trains and reloads")

        out3 = os.path.join(tmp, "gate_std")
        train.main(["--model", TINY, "--out", out3, "--gate", "elementwise", "--sinkfree_prob", "0",
                    "--tokens", str(64 * 2 * 2 * 4), "--seq_len", "64", "--micro_bs", "2", "--accum", "2",
                    "--warmup", "1", "--gate_lr", "1e-2", "--data", "synthetic", "--device", str(dev),
                    "--log_every", "1"])
        log3 = [json.loads(l) for l in open(os.path.join(out3, "train_log.jsonl"))]
        m3, _ = load_model(ckpt=out3, dtype=torch.float32, device=dev)
        moved = max(max((g.proj.bias - 3.0).abs().max().item(), g.proj.weight.abs().max().item())
                    for g in iter_gates(m3))
        check(log3[-1]["ce"] > 0 and moved > 1e-3,
              f"standard (no sink-free) run still learns via the next-token loss (gate moved {moved:.3f})")

        out4 = os.path.join(tmp, "gateonly")
        train.main(["--model", TINY, "--out", out4, "--gate", "elementwise", "--sinkfree_prob", "0.5",
                    "--windows", "16", "--freeze_base", "--gate_lr", "1e-2", "--tokens", str(64 * 2 * 2 * 3),
                    "--seq_len", "64", "--micro_bs", "2", "--accum", "2", "--warmup", "1",
                    "--data", "synthetic", "--device", str(dev), "--log_every", "1"])
        m4, _ = load_model(ckpt=out4, dtype=torch.float32, device=dev)
        b0 = build_base(TINY, torch.float32, device=dev)
        sd4 = m4.state_dict()
        base_same = all(torch.allclose(sd4[k], v.to(sd4[k].dtype), atol=1e-3)
                        for k, v in b0.state_dict().items() if k in sd4)
        moved4 = max((g.proj.bias - 3.0).abs().max().item() for g in iter_gates(m4))
        check(base_same and moved4 > 1e-3, f"gates-only: pretrained weights frozen, gates moved {moved4:.3f}")

        import evaluate
        r = evaluate.main(["--model", TINY, "--out", os.path.join(tmp, "base.json"), "--quick",
                           "--data", "synthetic", "--device", str(dev)])
        check("sinks" in r and "gate_mean_per_layer" not in r["sinks"], "base-model evaluation runs")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL SELF-TESTS PASSED")


if __name__ == "__main__":
    main()
