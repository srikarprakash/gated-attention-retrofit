"""Build the quantization re-run notebook: python build_quant_notebook.py

Run 1's quant suite was broken: evaluate.py runs every suite inside one torch.autocast region, whose weight-cast
cache hid the in-place quantized weights, so W4A16 equalled fp16 exactly and W8A8 / W6A6 quantized activations only.
quant.py now clears that cache. This notebook re-runs ONLY the quant suite, on the checkpoints the full run saved
(its notebook output, attached as an input), puts the new numbers into each results.json (keeping run 1's under
`quant_run1_activation_only`), redraws the figures and table, and zips them. No training.
"""
import json
import os

from build_notebook import FILES  # same code files as the main notebook (the import rebuilds that notebook too)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "quant_rerun_kaggle.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [md("""
# Quantization re-run (fix for run 1)

Run 1's W4A16 numbers equalled fp16 exactly, and W8A8 / W6A6 only quantized activations: PyTorch's autocast kept
an fp16 copy of the original weights for the whole evaluation, so the quantized weights were never used. `quant.py`
now clears that copy. This notebook re-runs **only** the quantization test on the 4 saved models + the base model
(about 15 minutes), then remakes the figures and the results table.

**Kaggle steps**
1. **Code -> New Notebook -> File -> Import Notebook**: upload this `.ipynb`.
2. Right-hand panel: **Add Input -> Your Work** -> pick the full-run notebook (the one whose output has
   `results_bundle.zip`). Its saved models come in with it.
3. **Settings -> Accelerator -> GPU T4 x2**, **Internet -> On**.
4. **Save Version -> Save & Run All (Commit)**.
5. When it's done: **Output** tab -> download `results_bundle_quantfix.zip`.
"""),
         code("""
MODEL = "HuggingFaceTB/SmolLM2-360M"
TRAINED = ["gate_sf", "nogate_sf", "gateonly_sf", "gate_std"]   # runs with a saved checkpoint
"""),
         code("""
!pip -q install "transformers==5.6.2" "datasets==4.8.5"
import os
os.makedirs("/kaggle/working/code", exist_ok=True)
import torch, transformers, datasets
print("torch", torch.__version__, "| transformers", transformers.__version__, "| datasets", datasets.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 1, "Turn on a GPU accelerator in the notebook settings"
"""),
         md("## Code (written to `/kaggle/working/code`)")]

for name in FILES:
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        cells.append(code(f"%%writefile /kaggle/working/code/{name}\n" + f.read()))

cells += [
    code("""
!cd /kaggle/working/code && python selftest.py --device cuda 2>&1 | grep -E "ok -|PASSED|Error|Traceback"
assert "clear_autocast_cache" in open("/kaggle/working/code/quant.py").read(), "old quant.py: rebuild this notebook"
"""),
    md("## Find run 1's saved models and results"),
    code("""
import glob, json, shutil
os.chdir("/kaggle/working")
ckpt = {}
for pt in sorted(glob.glob("/kaggle/input/**/runs/*/model.pt", recursive=True)):
    ckpt.setdefault(os.path.basename(os.path.dirname(pt)), os.path.dirname(pt))
missing = [n for n in TRAINED if n not in ckpt]
if missing:
    raise SystemExit(f"No saved model for {missing}. Add Input -> Your Work -> the full-run notebook "
                     f"(its output has runs/<name>/model.pt). Found: {sorted(ckpt)}")
for name in TRAINED + ["base"]:
    found = sorted(glob.glob(f"/kaggle/input/**/runs/{name}/results.json", recursive=True))
    if not found:
        raise SystemExit(f"runs/{name}/results.json not found in the attached output")
    old = json.load(open(found[0]))
    if old.get("quick"):
        raise SystemExit(f"{found[0]} is from a quick run: attach the FULL run's output instead")
    os.makedirs(f"runs/{name}", exist_ok=True)
    for f in ["results.json", "train_log.jsonl", "config.json"]:
        src = os.path.join(os.path.dirname(found[0]), f)
        if os.path.exists(src):
            shutil.copy(src, f"runs/{name}/{f}")
    print(f"{name:12s} results from {os.path.dirname(found[0])}" + (f", model {ckpt[name]}" if name in ckpt else ""))
"""),
    md("## Re-run the quantization test (one job queue per GPU)"),
    code("""
import subprocess, threading, queue, time
os.makedirs("quant", exist_ok=True)
q = queue.Queue()
for name in TRAINED + ["base"]:
    src = ["--ckpt", ckpt[name]] if name in ckpt else ["--model", MODEL, "--label", "base"]
    q.put((name, ["python", "-u", "evaluate.py", *src, "--suites", "quant", "--out", f"/kaggle/working/quant/{name}.json"]))
status = {}
def worker(gpu):
    while True:
        try:
            name, cmd = q.get_nowait()
        except queue.Empty:
            return
        status[name] = f"running on GPU {gpu}"
        with open(f"quant/{name}.log", "w") as log:
            rc = subprocess.call(cmd, cwd="/kaggle/working/code", stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
        status[name] = "done" if rc == 0 else f"FAILED (exit {rc}) - see quant/{name}.log"
        print(name, status[name], flush=True)
threads = [threading.Thread(target=worker, args=(g,)) for g in range(torch.cuda.device_count())]
t0 = time.time()
for t in threads: t.start()
for t in threads: t.join()
print("finished in", round((time.time() - t0) / 60, 1), "min:", status)
failed = [n for n, s in status.items() if s != "done"]
for n in failed:
    print("\\n==== tail of", n, "====\\n" + "".join(open(f"quant/{n}.log").readlines()[-30:]))
assert not failed, f"quant re-run failed for {failed}"
"""),
    md("## Put the new numbers into results.json (run 1's kept as `quant_run1_activation_only`)"),
    code("""
rows = []
for name in TRAINED + ["base"]:
    new = json.load(open(f"quant/{name}.json"))["quant"]
    r = json.load(open(f"runs/{name}/results.json"))
    old = r["quant"]
    # same model, same data, same code path: the unquantized number must match run 1's
    assert abs(new["fp16"] / old["fp16"] - 1) < 0.005, (name, new["fp16"], old["fp16"])
    assert new["w4a16"] != new["fp16"], f"{name}: W4A16 still equals fp16 - the fix is not active"
    r["quant_run1_activation_only"] = {"note": "run 1, autocast cache bug: weights stayed fp16, so w8a8 = a8 only, "
                                               "w6a6 = a6 only, w4a16 = fp16", **old}
    r["quant"] = new
    r["quant_fixed"] = True
    json.dump(r, open(f"runs/{name}/results.json", "w"), indent=2)
    rows.append((name, new["fp16"], new["w8a8"], new["w6a6"], new["w4a16"], old["w8a8"], old["w6a6"]))
print(f"{'run':12s} {'fp16':>8s} {'W8A8':>10s} {'W6A6':>12s} {'W4A16':>8s} | run 1 (activations only): {'A8':>8s} {'A6':>12s}")
for n, f16, w8, w6, w4, a8, a6 in rows:
    print(f"{n:12s} {f16:8.2f} {w8:10.2f} {w6:12.2f} {w4:8.2f} |                           {a8:8.2f} {a6:12.2f}")
"""),
    md("## Figures, table and bundle"),
    code("""
!cd /kaggle/working/code && python plots.py --runs /kaggle/working/runs --out /kaggle/working/figures
from IPython.display import Image, Markdown, display
display(Markdown(open("/kaggle/working/figures/results_table.md").read()))
display(Image("/kaggle/working/figures/fig_quant.png", width=640))
import zipfile
with zipfile.ZipFile("/kaggle/working/results_bundle_quantfix.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ["runs/*/results.json", "runs/*/train_log.jsonl", "runs/*/config.json", "quant/*", "figures/*", "code/*.py"]:
        for f in glob.glob(f"/kaggle/working/{pat}"):
            z.write(f, os.path.relpath(f, "/kaggle/working"))
print("wrote /kaggle/working/results_bundle_quantfix.zip", os.path.getsize("/kaggle/working/results_bundle_quantfix.zip") // 1024, "KB")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", os.path.abspath(OUT))
