"""Evaluate a base or retrofitted model. Writes one results.json.

Suites
  ppl        WikiText-2 perplexity (full causal attention)
  sinks      attention mass on the first token, per layer (+ gate statistics)
  massive    largest hidden-state magnitude per layer ("massive activations")
  streaming  long-text perplexity with window attention, with and without sink tokens
  quant      perplexity under simulated W8A8 / W6A6 / W4A16 quantization
  zeroshot   ARC-Easy, HellaSwag, LAMBADA accuracy (own log-likelihood scorer)

Examples
  python evaluate.py --model HuggingFaceTB/SmolLM2-360M --out runs/base/results.json --label base
  python evaluate.py --ckpt runs/gate_sf --out runs/gate_sf/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

from common import TINY, load_model, load_tokenizer, pick_device
from data import synthetic_ids, wikitext_ids
from gate import iter_gates
from masks import prepare_mask, window_mask
from quant import SETTINGS, Quantized

ALL_SUITES = "ppl,sinks,massive,streaming,quant,zeroshot"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="HF id of the base model (or use --ckpt)")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--label", default=None)
    p.add_argument("--suites", default=ALL_SUITES)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--data", default="wikitext", choices=["wikitext", "synthetic"])
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="amp", choices=["amp", "fp32"],
                   help="amp = fp32 weights + fp16 autocast (same numerics as training)")
    p.add_argument("--stream_len", type=int, default=4096)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--n_sink", type=int, default=4)
    p.add_argument("--zs_limit", type=int, default=1000)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- utils
def chunks_of(ids: torch.Tensor, seq_len: int, n: int | None):
    total = ids.numel() // seq_len
    if n is not None:
        total = min(total, n)
    return ids[: total * seq_len].view(total, seq_len)


@torch.no_grad()
def token_nll(model, x: torch.Tensor, mask=None) -> torch.Tensor:
    """Per-position next-token NLL, shape [B, T-1] (fp32)."""
    am = prepare_mask(mask, model, next(model.parameters()).dtype)
    logits = model(input_ids=x, attention_mask=am).logits
    return F.cross_entropy(logits[:, :-1].float().transpose(1, 2), x[:, 1:], reduction="none")


# --------------------------------------------------------------------------- suites
@torch.no_grad()
def eval_ppl(model, ids, dev, seq_len=1024, n_chunks=None, bs=4):
    data = chunks_of(ids, seq_len, n_chunks)
    tot, n = 0.0, 0
    for i in range(0, data.size(0), bs):
        nll = token_nll(model, data[i:i + bs].to(dev))
        tot += nll.sum().item()
        n += nll.numel()
    return math.exp(tot / n)


@torch.no_grad()
def eval_sinks(model, ids, dev, seq_len=512, n_seq=16, bs=2):
    data = chunks_of(ids, seq_len, n_seq)
    gates = list(iter_gates(model))
    for g in gates:
        g.reset_stats()
        g.record = True
    model.set_attn_implementation("eager")
    per_head = None
    try:
        for i in range(0, data.size(0), bs):
            out = model(input_ids=data[i:i + bs].to(dev), output_attentions=True)
            # A: [B, H, T, T]; attention of queries 1..T-1 on key 0
            cur = torch.stack([A[:, :, 1:, 0].float().mean(dim=(0, 2)) for A in out.attentions])  # [L, H]
            per_head = cur * data[i:i + bs].size(0) if per_head is None else per_head + cur * data[i:i + bs].size(0)
            del out
    finally:
        model.set_attn_implementation("sdpa")
    per_head = per_head / data.size(0)
    res = {
        "first_token_attn_per_layer": per_head.mean(1).tolist(),
        "first_token_attn_mean": per_head.mean().item(),
        "sink_head_frac": (per_head > 0.5).float().mean().item(),   # heads putting >50% on token 0
    }
    if gates:
        res["gate_mean_per_layer"] = [g.stat_sum / max(1, g.stat_n) for g in gates]
        res["gate_low_frac_per_layer"] = [g.stat_low / max(1, g.stat_n) for g in gates]
        res["gate_mean"] = sum(res["gate_mean_per_layer"]) / len(gates)
        for g in gates:
            g.record = False
    return res


@torch.no_grad()
def eval_massive(model, ids, dev, seq_len=512, n_seq=8, bs=2):
    data = chunks_of(ids, seq_len, n_seq)
    L = model.config.num_hidden_layers
    mx = torch.zeros(L)
    mx_first = torch.zeros(L)
    med = torch.zeros(L)
    for i in range(0, data.size(0), bs):
        out = model(input_ids=data[i:i + bs].to(dev), output_hidden_states=True)
        for l in range(L):
            h = out.hidden_states[l + 1].float().abs()
            mx[l] = max(mx[l], h.max().item())
            mx_first[l] = max(mx_first[l], h[:, 0].max().item())
            med[l] = med[l] + h.median().item() * data[i:i + bs].size(0)
        del out
    med = med / data.size(0)
    return {
        "max_abs_per_layer": mx.tolist(),
        "max_abs_first_token_per_layer": mx_first.tolist(),
        "median_abs_per_layer": med.tolist(),
        "max_abs": mx.max().item(),
        "max_to_median": (mx.max() / med.mean()).item(),
    }


@torch.no_grad()
def eval_streaming(model, ids, dev, seq_len=4096, n_seq=8, window=256, n_sink=4, n_bins=16):
    maxpos = getattr(model.config, "max_position_embeddings", seq_len)
    seq_len = min(seq_len, maxpos)
    data = chunks_of(ids, seq_len, n_seq)
    modes = {"full": None,
             "window": window_mask(seq_len, window, 0, dev),
             "window+sink": window_mask(seq_len, window, n_sink, dev)}
    res = {"seq_len": seq_len, "window": window, "n_sink": n_sink, "n_seq": data.size(0)}
    for name, mask in modes.items():
        nll = torch.zeros(seq_len - 1)
        for i in range(data.size(0)):
            nll += token_nll(model, data[i:i + 1].to(dev), mask)[0].cpu()
        nll /= data.size(0)
        bins = nll.view(-1)[: (seq_len - 1) // n_bins * n_bins].view(n_bins, -1).mean(1)
        res[name] = {"ppl_after_window": math.exp(nll[window:].mean().item()),
                     "ppl_all": math.exp(nll.mean().item()),
                     "nll_curve": bins.tolist()}
    return res


@torch.no_grad()
def eval_quant(model, ids, dev, seq_len=1024, n_chunks=40):
    res = {"fp16": eval_ppl(model, ids, dev, seq_len, n_chunks)}
    for name, (wb, ab, grp) in SETTINGS.items():
        with Quantized(model, wb, ab, grp):
            ppl = eval_ppl(model, ids, dev, seq_len, n_chunks)
        res[name] = ppl if math.isfinite(ppl) else float("inf")
    return res


# --------------------------------------------------------------------------- zero-shot
def _hs_pre(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load_task(name: str, limit: int):
    from datasets import load_dataset
    items = []   # (context, [continuations], gold_index)
    if name == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        for ex in ds:
            labels = ex["choices"]["label"]
            if ex["answerKey"] not in labels:
                continue
            items.append((f"Question: {ex['question']}\nAnswer:",
                          [" " + c for c in ex["choices"]["text"]], labels.index(ex["answerKey"])))
    elif name == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for ex in ds:
            ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
            items.append((_hs_pre(ex["activity_label"] + ": " + ctx),
                          [" " + _hs_pre(e) for e in ex["endings"]], int(ex["label"])))
    elif name == "lambada":
        ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
        for ex in ds:
            ctx, last = ex["text"].rsplit(" ", 1)
            items.append((ctx, [" " + last], 0))
    else:
        raise ValueError(name)
    return items[:limit]


@torch.no_grad()
def score(model, tok, pairs, dev, bs=8, max_len=1024):
    """For each (context, continuation): (sum logprob, all-greedy?)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = []
    for ctx, cont in pairs:
        c = tok(ctx, add_special_tokens=False)["input_ids"]
        x = tok(cont, add_special_tokens=False)["input_ids"]
        enc.append(((c + x)[-max_len:], len(x)))
    out = []
    for i in range(0, len(enc), bs):
        batch = enc[i:i + bs]
        T = max(len(ids) for ids, _ in batch)
        inp = torch.full((len(batch), T), pad, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for b, (ids, _) in enumerate(batch):
            inp[b, :len(ids)] = torch.tensor(ids)
            att[b, :len(ids)] = 1
        logp = F.log_softmax(model(input_ids=inp.to(dev), attention_mask=att.to(dev)).logits.float(), -1)
        for b, (ids, n) in enumerate(batch):
            L = len(ids)
            tgt = torch.tensor(ids[L - n:], device=dev)
            lp = logp[b, L - n - 1:L - 1]
            out.append((lp.gather(-1, tgt[:, None]).sum().item(), bool((lp.argmax(-1) == tgt).all())))
    return out


def eval_zeroshot(model, tok, dev, limit):
    res = {}
    for task in ["arc_easy", "hellaswag", "lambada"]:
        try:
            items = load_task(task, limit)
        except Exception as e:     # dataset unavailable -> skip, keep the run alive
            res[task] = {"error": repr(e)[:200]}
            continue
        pairs = [(c, x) for c, conts, _ in items for x in conts]
        scored = score(model, tok, pairs, dev)
        k = correct = correct_norm = 0
        for ctx, conts, gold in items:
            s = scored[k:k + len(conts)]
            k += len(conts)
            if task == "lambada":
                correct += s[0][1]
                continue
            ll = [v[0] for v in s]
            lln = [v[0] / len(c) for v, c in zip(s, conts)]
            correct += int(max(range(len(ll)), key=ll.__getitem__) == gold)
            correct_norm += int(max(range(len(lln)), key=lln.__getitem__) == gold)
        r = {"n": len(items), "acc": correct / max(1, len(items))}
        if task != "lambada":
            r["acc_norm"] = correct_norm / max(1, len(items))
        res[task] = r
    return res


# --------------------------------------------------------------------------- main
def run(model, tok, ids, dev, suites, quick, args):
    q = quick
    out = {}
    timings = {}
    for s in suites:
        t = time.time()
        if s == "ppl":
            out["ppl_wikitext"] = eval_ppl(model, ids, dev, 1024 if not q else 256, None if not q else 4)
        elif s == "sinks":
            out["sinks"] = eval_sinks(model, ids, dev, 512 if not q else 128, 16 if not q else 2)
        elif s == "massive":
            out["massive"] = eval_massive(model, ids, dev, 512 if not q else 128, 8 if not q else 2)
        elif s == "streaming":
            out["streaming"] = eval_streaming(model, ids, dev,
                                              args.stream_len if not q else 512, 8 if not q else 1,
                                              args.window if not q else 64, args.n_sink)
        elif s == "quant":
            out["quant"] = eval_quant(model, ids, dev, 1024 if not q else 256, 40 if not q else 2)
        elif s == "zeroshot":
            if tok is None:
                continue
            out["zeroshot"] = eval_zeroshot(model, tok, dev, args.zs_limit if not q else 20)
        timings[s] = round(time.time() - t, 1)
        print(f"[eval] {s} done in {timings[s]}s: {json.dumps(out.get(s if s != 'ppl' else 'ppl_wikitext'))[:300]}",
              flush=True)
    out["eval_seconds"] = timings
    return out


def main(argv=None):
    args = parse_args(argv)
    dev = pick_device(args.device)
    amp = args.dtype == "amp" and dev.type == "cuda"
    model, meta = load_model(args.model, args.ckpt, dtype=torch.float32, attn="sdpa", device=dev)
    model.eval()
    model_id = args.model or meta["model_id"]
    tok = load_tokenizer(model_id)
    if args.data == "synthetic" or tok is None:
        ids = synthetic_ids(model.config.vocab_size, 20_000)
    else:
        ids = wikitext_ids(tok, "test")
    suites = [s for s in args.suites.split(",") if s]
    res = {"label": args.label or meta.get("label") or os.path.basename(os.path.normpath(args.ckpt or model_id)),
           "model_id": model_id, "gate": meta.get("gate", "none"), "train_meta": meta, "quick": args.quick}
    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
        res.update(run(model, tok, ids, dev, suites, args.quick, args))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[eval] wrote {args.out}", flush=True)
    return res


if __name__ == "__main__":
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
