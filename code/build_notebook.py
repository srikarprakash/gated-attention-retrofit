"""Bundle the code into one self-contained Kaggle notebook: python build_notebook.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["gate.py", "masks.py", "numerics.py", "common.py", "data.py", "quant.py", "train.py", "evaluate.py",
         "plots.py", "selftest.py"]
OUT = os.path.join(HERE, "..", "gated_retrofit_kaggle.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [md("""
# Retrofitting Gated Attention into a Pretrained LLM

Extends *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*
(Qiu et al., NeurIPS 2025). We add the sigmoid output gate to an already-trained model
(SmolLM2-360M) with short self-distillation and **sink-free training** (random sliding-window masks),
then measure attention sinks, massive activations, streaming perplexity and quantization robustness.

**Kaggle settings:** Accelerator = **GPU T4 x2**, Internet = **On**.

1. First run with `MODE = "quick"` (about 35 minutes) to check everything works.
2. Then set `MODE = "full"` and use **Save Version -> Save & Run All (Commit)** (about 8-9 hours).
3. Download `results_bundle.zip` from the Output tab.
"""),
         code("""
MODE = "quick"          # "quick" = pipeline check (~35 min) | "full" = real experiments (~8-9 h)
MODEL = "HuggingFaceTB/SmolLM2-360M"
TOKENS_FULL = 15e6      # training tokens per run in full mode (~1,100-1,400 tok/s on a T4 -> ~3-3.8 h)
MAX_TRAIN_MIN = 230     # hard cap per training run, so all 4 runs + evals fit in Kaggle's 12 h
RUN_HEADWISE = False    # extra ablation: headwise gate (+~2.5 h)
"""),
         code("""
!pip -q install "transformers==5.6.2" "datasets==4.8.5"
import os
os.makedirs("/kaggle/working/code", exist_ok=True)
import torch, transformers, datasets
print("torch", torch.__version__, "| transformers", transformers.__version__, "| datasets", datasets.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 1, "Turn on a GPU accelerator (T4 x2) in the notebook settings"
"""),
         md("## Code (written to `/kaggle/working/code`)")]

for name in FILES:
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        src = f.read()
    cells.append(code(f"%%writefile /kaggle/working/code/{name}\n" + src))

cells += [
    code("""
!cd /kaggle/working/code && python selftest.py --device cuda 2>&1 | grep -E "ok -|PASSED|Error|Traceback"
"""),
    md("## Run all experiments (one job queue per GPU)"),
    code("""
import os, subprocess, threading, queue, time, json, glob, torch
CODE, RUNS = "/kaggle/working/code", "/kaggle/working/runs"
os.makedirs(RUNS, exist_ok=True)
quick = MODE == "quick"
tokens = 1e6 if quick else TOKENS_FULL
train_common = ["--model", MODEL, "--tokens", str(int(tokens)), "--eval_after"] + \\
               (["--eval_quick", "--warmup", "10"] if quick else ["--max_minutes", str(MAX_TRAIN_MIN)])
jobs = [
    # name          what is trained                       sink-free batches
    ("gate_sf",     ["train.py", "--gate", "elementwise", "--sinkfree_prob", "0.5"] + train_common),
    ("nogate_sf",   ["train.py", "--gate", "none",        "--sinkfree_prob", "0.5"] + train_common),
    ("gateonly_sf", ["train.py", "--gate", "elementwise", "--sinkfree_prob", "0.5",
                     "--freeze_base", "--gate_lr", "5e-3"] + train_common),
    ("gate_std",    ["train.py", "--gate", "elementwise", "--sinkfree_prob", "0"]   + train_common),
    ("base",        ["evaluate.py", "--model", MODEL, "--label", "base"] + (["--quick"] if quick else [])),
]
if RUN_HEADWISE:
    jobs.append(("gate_hw_sf", ["train.py", "--gate", "headwise", "--sinkfree_prob", "0.5"] + train_common))

q = queue.Queue()
for name, cmd in jobs:
    if os.path.exists(f"{RUNS}/{name}/results.json"):
        print("skip (already done):", name)
        continue
    out = ["--out", f"{RUNS}/{name}/results.json"] if cmd[0] == "evaluate.py" else ["--out", f"{RUNS}/{name}"]
    q.put((name, ["python", "-u"] + cmd + out))

status = {}
def worker(gpu):
    while True:
        try:
            name, cmd = q.get_nowait()
        except queue.Empty:
            return
        os.makedirs(f"{RUNS}/{name}", exist_ok=True)
        status[name] = f"running on GPU {gpu}"
        with open(f"{RUNS}/{name}.log", "w") as log:
            rc = subprocess.call(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                                      "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        status[name] = "done" if rc == 0 else f"FAILED (exit {rc}) - see runs/{name}.log"

threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, torch.cuda.device_count()))]
for t in threads: t.start()
t0 = time.time()
while any(t.is_alive() for t in threads):
    time.sleep(60 if quick else 600)
    print(f"--- {(time.time()-t0)/60:.0f} min ---")
    for name, st in status.items():
        last = ""
        if os.path.exists(f"{RUNS}/{name}.log"):
            lines = [l for l in open(f"{RUNS}/{name}.log") if l.strip()]
            last = lines[-1].strip()[:160] if lines else ""
        print(f"{name:11s} {st:22s} {last}")
for t in threads: t.join()
print("FINISHED in", round((time.time()-t0)/60), "min:", status)
"""),
    code("""
# Speed check: estimated hours for full mode (from the measured tokens/sec)
for log in sorted(glob.glob(f"{RUNS}/*/train_log.jsonl")):
    rows = [json.loads(l) for l in open(log)]
    if rows:
        tps = rows[-1]["tok_per_s"]
        mem = rows[-1].get("max_mem_gb") or 0
        print(f"{log.split('/')[-2]:11s} {tps:,.0f} tok/s, peak {mem:.1f} GB -> {TOKENS_FULL/tps/3600:.1f} h per full run")
for name in status:
    if "FAILED" in status[name]:
        print("\\n==== tail of", name, "====")
        print("".join(open(f"{RUNS}/{name}.log").readlines()[-30:]))
"""),
    md("## Figures and tables"),
    code("""
!cd /kaggle/working/code && python plots.py --runs /kaggle/working/runs --out /kaggle/working/figures
from IPython.display import Image, display
for f in sorted(glob.glob("/kaggle/working/figures/*.png")):
    print(f); display(Image(f, width=640))
"""),
    code("""
# Small bundle to download (results, logs, figures, code) - checkpoints stay on Kaggle
import zipfile
with zipfile.ZipFile("/kaggle/working/results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["runs/*/results.json", "runs/*/train_log.jsonl", "runs/*/config.json", "runs/*.log",
                "figures/*", "code/*.py"]:
        for f in glob.glob(f"/kaggle/working/{pat}"):
            z.write(f, os.path.relpath(f, "/kaggle/working"))
print("wrote /kaggle/working/results_bundle.zip", os.path.getsize("/kaggle/working/results_bundle.zip") // 1024, "KB")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", os.path.abspath(OUT))
