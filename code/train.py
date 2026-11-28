"""Retrofit gated attention into a pretrained LLM (our method).

Student = base model (+ optional gates). Teacher = frozen copy of the base model.
Loss = KL(teacher || student) + ce_weight * next-token cross-entropy on FineWeb-Edu.
The KL term keeps the base model's knowledge; the CE term is ordinary continued
pretraining, so the "standard" (no sink-free) runs are real fine-tuning baselines
(with KL alone they would get exactly zero gradient, as student == teacher at init).
Gradients w.r.t. the student logits are computed in closed form to save GPU memory.

Sink-free training: with probability --sinkfree_prob a micro-batch uses a
sliding-window mask of width W for the student, so no "first token" is visible to
late queries and the attention sink is unavailable. The teacher sees the same
window plus its first --teacher_sinks tokens (StreamingLLM pattern), so it still
gives good targets. To match them, the student has to find another way for a head
to "do nothing" -- the gate.

Example:
  python train.py --model HuggingFaceTB/SmolLM2-360M --gate elementwise \
      --sinkfree_prob 0.5 --tokens 25e6 --out runs/gate_sf --eval_after
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from common import TINY, build_base, load_tokenizer, pick_device, save_checkpoint
from data import fineweb_token_stream, packed_batches, synthetic_batches
from gate import gate_parameters, iter_gates, retrofit_gates
from masks import window_mask


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    p.add_argument("--out", required=True)
    p.add_argument("--gate", default="elementwise", choices=["none", "elementwise", "headwise"])
    p.add_argument("--init_bias", type=float, default=3.0)
    p.add_argument("--sinkfree_prob", type=float, default=0.5)
    p.add_argument("--windows", default="128,256,512")
    p.add_argument("--teacher_sinks", type=int, default=4)
    p.add_argument("--tokens", type=float, default=25e6)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--micro_bs", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--gate_lr", type=float, default=2e-3)
    p.add_argument("--freeze_base", action="store_true",
                   help="train only the gates (all pretrained weights frozen)")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--ce_weight", type=float, default=0.5, help="weight of next-token CE next to the KL term")
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing")
    p.add_argument("--train_embeddings", action="store_true")
    p.add_argument("--data", default="fineweb", choices=["fineweb", "synthetic"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--max_minutes", type=float, default=0,
                   help="stop training after this many minutes (0 = no limit); checkpoint + eval still run")
    p.add_argument("--eval_after", action="store_true")
    p.add_argument("--eval_quick", action="store_true")
    p.add_argument("--label", default=None)
    return p.parse_args(argv)


def kd_loss(s_logits, t_logits, chunk: int = 2048):
    """Mean over tokens of KL(p_teacher || p_student) with autograd (reference, used in tests)."""
    s = s_logits.reshape(-1, s_logits.size(-1))
    t = t_logits.reshape(-1, t_logits.size(-1))
    total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, s.size(0), chunk):
        ls = F.log_softmax(s[i:i + chunk].float(), dim=-1)
        lt = F.log_softmax(t[i:i + chunk].float(), dim=-1)
        total = total + F.kl_div(ls, lt, log_target=True, reduction="sum")
    return total / s.size(0)


def next_token_targets(x: torch.Tensor) -> torch.Tensor:
    """Flat next-token targets for every position of x [B, T]; -100 (ignored) at the last position."""
    tgt = torch.full_like(x, -100)
    tgt[:, :-1] = x[:, 1:]
    return tgt.reshape(-1)


@torch.no_grad()
def kd_value_and_grad(s_logits, t_logits, scale_fn=lambda g: g, chunk: int = 512,
                      targets=None, ce_weight: float = 0.0):
    """Memory-light loss  L = KL(p_teacher || p_student) + ce_weight * CE(next token).

    Returns (mean KL, mean CE, dL/ds_logits). Gradients w.r.t. the student logits are
    closed-form -- KL: (p_s - p_t) / N,  CE: (p_s - onehot(y)) / N_valid -- so no fp32
    [tokens x vocab] tensors are kept for autograd. `scale_fn` applies the loss-scaler /
    accumulation factor in fp32 before casting to the logits dtype.
    """
    V = s_logits.size(-1)
    s = s_logits.detach().reshape(-1, V)
    t = t_logits.reshape(-1, V)
    n = s.size(0)
    use_ce = ce_weight > 0 and targets is not None
    n_valid = max(1, int((targets >= 0).sum())) if use_ce else 1
    grad = torch.empty_like(s)
    kl_sum = torch.zeros((), dtype=torch.float32, device=s.device)
    ce_sum = torch.zeros((), dtype=torch.float32, device=s.device)
    for i in range(0, n, chunk):
        ls = F.log_softmax(s[i:i + chunk].float(), dim=-1)
        lt = F.log_softmax(t[i:i + chunk].float(), dim=-1)
        pt = lt.exp()
        ps = ls.exp()
        kl_sum += (pt * (lt - ls)).sum()
        g = (ps - pt) / n
        if use_ce:
            tc = targets[i:i + chunk]
            rows = torch.nonzero(tc >= 0).squeeze(1)
            if rows.numel():
                ce_sum += -ls[rows, tc[rows]].sum()
                gce = torch.zeros_like(ps)
                gce[rows] = ps[rows]
                gce[rows, tc[rows]] -= 1.0
                g += (ce_weight / n_valid) * gce
                del gce
        grad[i:i + chunk] = scale_fn(g).to(grad.dtype)
        del ls, lt, pt, ps, g
    return kl_sum / n, ce_sum / n_valid, grad.view_as(s_logits)


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = pick_device(args.device)
    cuda = dev.type == "cuda"
    os.makedirs(args.out, exist_ok=True)
    label = args.label or os.path.basename(os.path.normpath(args.out))

    # ---------------- models ----------------
    student = build_base(args.model, dtype=torch.float32, attn="sdpa", device=dev)
    # same numerics as the student (fp32 weights + fp16 autocast): KL is exactly 0 at init
    teacher = build_base(args.model, dtype=torch.float32, attn="sdpa", device=dev)
    teacher.eval().requires_grad_(False)
    if args.gate != "none":
        retrofit_gates(student, mode=args.gate, init_bias=args.init_bias)
    if not args.train_embeddings:
        student.get_input_embeddings().weight.requires_grad_(False)
        student.get_output_embeddings().weight.requires_grad_(False)
    if args.freeze_base:
        if args.gate == "none":
            raise ValueError("--freeze_base needs gates (nothing else would be trained)")
        student.requires_grad_(False)
        for p_ in gate_parameters(student):
            p_.requires_grad_(True)
    if not args.no_grad_ckpt:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()

    gate_ids = {id(p) for p in gate_parameters(student)}
    gate_params = [p for p in student.parameters() if id(p) in gate_ids]
    base_params = [p for p in student.parameters() if p.requires_grad and id(p) not in gate_ids]
    groups = [{"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if gate_params:
        groups.append({"params": gate_params, "lr": args.gate_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    n_gate = sum(p.numel() for p in gate_params)
    n_train = sum(p.numel() for p in base_params) + n_gate

    tokens_per_step = args.seq_len * args.micro_bs * args.accum
    total_steps = max(1, int(args.tokens // tokens_per_step))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.warmup, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    windows = [int(w) for w in args.windows.split(",")]

    # ---------------- data ----------------
    if args.data == "synthetic":
        batches = synthetic_batches(student.config.vocab_size, args.seq_len, args.micro_bs, args.seed)
    else:
        tok = load_tokenizer(args.model)
        batches = packed_batches(fineweb_token_stream(tok, seed=args.seed), args.seq_len, args.micro_bs)

    meta = {"model_id": args.model, "gate": args.gate, "init_bias": args.init_bias, "label": label,
            "args": vars(args), "trainable_params": n_train, "gate_params": n_gate,
            "total_steps": total_steps, "tokens_per_step": tokens_per_step}
    print(json.dumps({k: v for k, v in meta.items() if k != "args"}), flush=True)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "w")

    masks = {}
    def get_masks(W):
        if W not in masks:
            masks[W] = (window_mask(args.seq_len, W, 0, dev),
                        window_mask(args.seq_len, W, args.teacher_sinks, dev))
        return masks[W]

    t0 = time.time()
    micro_seen = skipped = 0
    acc = {"loss": 0.0, "ce": 0.0, "kl_full": 0.0, "n_full": 0, "kl_sf": 0.0, "n_sf": 0}
    for step in range(total_steps):
        for _ in range(args.accum):
            x = next(batches).to(dev, non_blocking=True)
            sinkfree = rng.random() < args.sinkfree_prob
            if sinkfree:
                m_student, m_teacher = get_masks(rng.choice(windows))
            else:
                m_student = m_teacher = None
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                with torch.no_grad():
                    t_logits = teacher(input_ids=x, attention_mask=m_teacher).logits
                s_logits = student(input_ids=x, attention_mask=m_student).logits
            kl, ce, grad = kd_value_and_grad(s_logits, t_logits, lambda g: scaler.scale(g / args.accum),
                                             targets=next_token_targets(x), ce_weight=args.ce_weight)
            kl, ce = kl.item(), ce.item()
            loss = kl + args.ce_weight * ce
            micro_seen += 1
            if not math.isfinite(loss):
                # safety net: skip this micro-batch, but stop if it keeps happening
                skipped += 1
                info = {"skip_step": step, "sinkfree": sinkfree,
                        "teacher_finite": bool(torch.isfinite(t_logits).all()),
                        "student_finite": bool(torch.isfinite(s_logits).all()), "skipped_total": skipped}
                print(json.dumps(info), flush=True)
                del t_logits, s_logits, grad
                if micro_seen >= 40 and skipped > 0.05 * micro_seen:
                    raise RuntimeError(f"too many non-finite batches ({skipped}/{micro_seen})")
                continue
            del t_logits
            s_logits.backward(grad)
            del s_logits, grad
            acc["loss"] += loss
            acc["ce"] += ce
            key = "sf" if sinkfree else "full"
            acc["kl_" + key] += kl
            acc["n_" + key] += 1
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()

        over_time = args.max_minutes > 0 and (time.time() - t0) > args.max_minutes * 60
        if (step + 1) % args.log_every == 0 or step == total_steps - 1 or over_time:
            el = time.time() - t0
            tps = (step + 1) * tokens_per_step / el
            n = acc["n_full"] + acc["n_sf"]
            rec = {"step": step + 1, "tokens": (step + 1) * tokens_per_step,
                   "loss": acc["loss"] / max(1, n), "ce": acc["ce"] / max(1, n),
                   "kl_full": acc["kl_full"] / max(1, acc["n_full"]) if acc["n_full"] else None,
                   "kl_sinkfree": acc["kl_sf"] / max(1, acc["n_sf"]) if acc["n_sf"] else None,
                   "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0],
                   "tok_per_s": tps, "eta_min": (total_steps - step - 1) * tokens_per_step / tps / 60,
                   "max_mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30 if cuda else None,
                   "skipped_batches": skipped, "loss_scale": scaler.get_scale() if cuda else None}
            gates = list(iter_gates(student))
            if gates:
                with torch.no_grad():
                    rec["gate_bias_mean"] = float(torch.stack([g.proj.bias.float().mean() for g in gates]).mean())
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            acc = {"loss": 0.0, "ce": 0.0, "kl_full": 0.0, "n_full": 0, "kl_sf": 0.0, "n_sf": 0}
        if over_time:
            meta["stopped_early_at_step"] = step + 1
            print(json.dumps({"stopped_early_at_step": step + 1, "of": total_steps}), flush=True)
            break

    log_f.close()
    meta["train_minutes"] = (time.time() - t0) / 60
    save_checkpoint(student, args.out, meta)
    print(f"saved checkpoint to {args.out} ({meta['train_minutes']:.1f} min)", flush=True)

    if args.eval_after:
        import gc
        del teacher, opt, scaler, student, groups, gate_params, base_params
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        import evaluate
        ev = ["--ckpt", args.out, "--out", os.path.join(args.out, "results.json"), "--label", label]
        if args.data == "synthetic":
            ev += ["--data", "synthetic"]
        if args.eval_quick:
            ev += ["--quick"]
        if args.device:
            ev += ["--device", args.device]
        evaluate.main(ev)


if __name__ == "__main__":
    # os._exit: dataset-streaming threads can keep a crashed process alive forever
    import sys
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
