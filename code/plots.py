"""Make report/slide figures and tables from runs/*/results.json.

  python plots.py --runs runs --out figures
Writes PNG figures, results_table.md and results_table.tex.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed run order -> fixed colour/marker (colour follows the run, never its rank).
RUNS = [
    ("base",       "Base model",                 "#2a78d6", "o", ""),
    ("nogate_std", "Fine-tune, no gate",         "#eb6834", "s", "//"),
    ("nogate_sf",  "Sink-free FT, no gate",      "#1baf7a", "^", "\\\\"),
    ("gate_std",   "Gate retrofit",              "#eda100", "D", ".."),
    ("gate_sf",    "Gate + sink-free (ours)",    "#e87ba4", "P", "xx"),
    ("gateonly_sf", "Gates only + sink-free",    "#008300", "v", "--"),
]
STYLE = {k: dict(label=l, color=c, marker=m, hatch=h) for k, l, c, m, h in RUNS}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 5,
})


def load(runs_dir):
    res = {}
    for path in glob.glob(os.path.join(runs_dir, "*", "results.json")):
        key = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            res[key] = json.load(f)
        log = os.path.join(os.path.dirname(path), "train_log.jsonl")
        if os.path.exists(log):
            res[key]["train_log"] = [json.loads(l) for l in open(log)]
    order = [k for k, *_ in RUNS if k in res] + sorted(k for k in res if k not in STYLE)
    return {k: res[k] for k in order}


def style(k):
    return STYLE.get(k, dict(label=k, color="#888888", marker="x", hatch=""))


def finish(ax, logy, values):
    """Legend below the plot; log scale only when values span > 5x; plain tick labels."""
    vals = [v for v in values if v is not None and math.isfinite(v) and v > 0]
    if logy and vals and max(vals) / min(vals) > 5:
        ax.set_yscale("log")
        ax.set_ylabel(ax.get_ylabel() + " (log scale)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))


def per_layer_plot(res, getter, ylabel, title, path, logy=False, keys=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    allv = []
    for k, r in res.items():
        if keys and k not in keys:
            continue
        y = getter(r)
        if y is None:
            continue
        s = style(k)
        allv += list(y)
        ax.plot(range(len(y)), y, color=s["color"], marker=s["marker"], markevery=max(1, len(y) // 8), label=s["label"])
    if not allv:
        plt.close(fig)
        return
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    finish(ax, logy, allv)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grouped_bars(res, groups, getter, ylabel, title, path, logy=True):
    keys = [k for k in res if all(getter(res[k], g) is not None for g in groups)]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    width = 0.8 / len(keys)
    allv = []
    for i, k in enumerate(keys):
        s = style(k)
        xs = [j + (i - (len(keys) - 1) / 2) * width for j in range(len(groups))]
        vals = [getter(res[k], g) for g in groups]
        vals = [v if (v is not None and math.isfinite(v)) else float("nan") for v in vals]
        allv += vals
        ax.bar(xs, vals, width * 0.92, color=s["color"], hatch=s["hatch"], edgecolor="white",
               linewidth=0.6, label=s["label"])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] if isinstance(g, tuple) else g for g in groups])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", visible=False)
    finish(ax, logy, allv)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def window_curve(res, path):
    """Window-only NLL along a 4,096-token text, per 256-token bin, after the window has filled.
    Base model with 4 sinks (StreamingLLM) is the reference; base without sinks is off the scale (5.7-7.5)."""
    series = [(k, "window") for k in ("nogate_sf", "gate_sf", "gateonly_sf") if k in res]
    if "base" in res:
        series.append(("base", "window+sink"))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, mode in series:
        st = g(res[k], "streaming")
        curve = g(st, mode, "nll_curve")
        if curve is None:
            continue
        width = (st["seq_len"] - 1) // len(curve)
        xs = [(i + 0.5) * width for i in range(len(curve))][1:]  # bin 0 lies inside the window: all models equal
        s = style(k)
        label = s["label"] + (", with 4 sinks" if mode == "window+sink" else ", no sinks")
        ax.plot(xs, curve[1:], color=s["color"], marker=s["marker"], markersize=4, label=label)
    ax.set_xlabel("Token position in a 4,096-token text (256-token window)")
    ax.set_ylabel("Next-token loss (nats)")
    ax.set_title("Window attention: loss at each position", loc="left", color=INK, fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mask_figure(path, T=16, W=5, n_sink=2):
    """The three attention patterns: full causal (normal batches), window (student, sink-free batches),
    window + sinks (teacher on sink-free batches)."""
    import numpy as np
    from matplotlib.colors import ListedColormap
    q, k = np.indices((T, T))
    causal = k <= q
    window = causal & (q - k < W)
    sinks = window | (causal & (k < n_sink))
    panels = [("Full causal\n(normal batches)", causal.astype(int)),
              (f"Window, W={W}\n(student, sink-free batches)", window.astype(int)),
              (f"Window + {n_sink} sinks\n(teacher, sink-free batches)", window.astype(int) + 2 * (sinks & ~window))]
    cmap = ListedColormap(["#f3f2ee", "#2a78d6", "#eb6834"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for ax, (title, m) in zip(axes, panels):
        ax.imshow(m, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([np.arange(-0.5, T, 1)][0], minor=True)
        ax.set_yticks([np.arange(-0.5, T, 1)][0], minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_xlabel("key position", fontsize=8, color=MUTED)
        ax.set_ylabel("query position", fontsize=8, color=MUTED)
        ax.set_title(title, fontsize=9, color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#2a78d6", label="visible key"), Patch(color="#eb6834", label="sink token kept visible"),
                        Patch(color="#f3f2ee", label="masked")], loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def g(r, *path):
    for p in path:
        if not isinstance(r, dict) or p not in r:
            return None
        r = r[p]
    return r


def fmt(v, nd=2, pct=False):
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return "inf"
    return f"{100 * v:.1f}" if pct else f"{v:.{nd}f}"


def tables(res, out):
    cols = [
        ("WikiText PPL", lambda r: fmt(g(r, "ppl_wikitext"))),
        ("Sink attn %", lambda r: fmt(g(r, "sinks", "first_token_attn_mean"), pct=True)),
        ("Sink heads %", lambda r: fmt(g(r, "sinks", "sink_head_frac"), pct=True)),
        ("Max |h|", lambda r: fmt(g(r, "massive", "max_abs"), 0)),
        ("Window PPL", lambda r: fmt(g(r, "streaming", "window", "ppl_after_window"))),
        ("Window+sink PPL", lambda r: fmt(g(r, "streaming", "window+sink", "ppl_after_window"))),
        ("W8A8 PPL", lambda r: fmt(g(r, "quant", "w8a8"))),
        ("W6A6 PPL", lambda r: fmt(g(r, "quant", "w6a6"))),
        ("W4A16 PPL", lambda r: fmt(g(r, "quant", "w4a16"))),
        ("ARC-e", lambda r: fmt(g(r, "zeroshot", "arc_easy", "acc_norm"), pct=True)),
        ("HellaSwag", lambda r: fmt(g(r, "zeroshot", "hellaswag", "acc_norm"), pct=True)),
        ("LAMBADA", lambda r: fmt(g(r, "zeroshot", "lambada", "acc"), pct=True)),
    ]
    rows = [[style(k)["label"]] + [f(r) for _, f in cols] for k, r in res.items()]
    head = ["Model"] + [c for c, _ in cols]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    open(os.path.join(out, "results_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    tex = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
           " & ".join(head).replace("%", "\\%").replace("|h|", "$|h|$") + " \\\\", "\\midrule"]
    tex += [" & ".join(r).replace("%", "\\%") + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "results_table.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = load(a.runs)
    if not res:
        raise SystemExit(f"no results.json under {a.runs}")

    per_layer_plot(res, lambda r: g(r, "sinks", "first_token_attn_per_layer"),
                   "Attention on first token", "Attention sink per layer",
                   os.path.join(a.out, "fig_sink_per_layer.png"))
    per_layer_plot(res, lambda r: g(r, "massive", "max_abs_per_layer"),
                   "Max |hidden state|", "Massive activations per layer",
                   os.path.join(a.out, "fig_massive_per_layer.png"), logy=True)
    per_layer_plot(res, lambda r: g(r, "sinks", "gate_mean_per_layer"),
                   "Mean gate value", "Learned gate openness per layer",
                   os.path.join(a.out, "fig_gate_per_layer.png"))
    grouped_bars(res, [("full", "Full attention"), ("window", "Window, no sink"), ("window+sink", "Window + 4 sinks")],
                 lambda r, grp: g(r, "streaming", grp[0], "ppl_after_window"),
                 "Perplexity", "Long-text perplexity after the window",
                 os.path.join(a.out, "fig_streaming.png"))
    grouped_bars(res, [("fp16", "FP16"), ("w8a8", "W8A8"), ("w6a6", "W6A6"), ("w4a16", "W4A16")],
                 lambda r, grp: g(r, "quant", grp[0]),
                 "Perplexity", "Perplexity under simulated quantization",
                 os.path.join(a.out, "fig_quant.png"))
    # the same, as "times the fp16 perplexity", without W6A6 (it fails for every model and hides the rest)
    grouped_bars(res, [("w8a8", "W8A8"), ("w4a16", "W4A16")],
                 lambda r, grp: (g(r, "quant", grp[0]) / g(r, "quant", "fp16")) if g(r, "quant", "fp16") else None,
                 "Perplexity / fp16 perplexity", "Quantization damage relative to fp16",
                 os.path.join(a.out, "fig_quant_relative.png"), logy=False)
    window_curve(res, os.path.join(a.out, "fig_window_curve.png"))
    mask_figure(os.path.join(a.out, "fig_masks.png"))

    # training curves
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    allv = []
    for k, r in res.items():
        log = r.get("train_log")
        if not log:
            continue
        s = style(k)
        xs = [row["tokens"] / 1e6 for row in log]
        ys = [row["kl_sinkfree"] if row.get("kl_sinkfree") is not None else row["kl_full"] for row in log]
        ys = [y if y is not None else float("nan") for y in ys]
        allv += ys
        ax.plot(xs, ys, color=s["color"], label=s["label"])
    ax.set_xlabel("Training tokens (M)")
    ax.set_ylabel("KL to teacher")
    ax.set_title("Distillation loss (sink-free batches where used)", loc="left", color=INK, fontsize=11)
    finish(ax, True, allv)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_train_kl.png"))
    plt.close(fig)

    tables(res, a.out)
    print(f"figures written to {a.out}")


if __name__ == "__main__":
    main()
