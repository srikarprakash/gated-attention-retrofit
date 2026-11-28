# Retrofitting Gated Attention with Sink-Free Self-Distillation

Extension of *Gated Attention for Large Language Models: Non-linearity, Sparsity, and
Attention-Sink-Free* (Qiu et al., NeurIPS 2025, arXiv:2505.06708). The original paper adds a
sigmoid gate after SDPA and trains models **from scratch**. We add the gate to an
**existing** model (SmolLM2-360M), train briefly, and test whether the model can work without attention sinks.

## Our contributions
1. **Exact-identity retrofit** (`gate.py`). The gate projection starts with zero weight and bias `b0 = 3`, and its
   output is rescaled by `1/sigmoid(b0)`, so the retrofitted model is exactly the original at step 0.
2. **Sink-free self-distillation** (`train.py`, `masks.py`). The student is trained to match the frozen original
   model. On half of the batches the student sees only a sliding window (no first token), while the teacher sees
   the window plus 4 sink tokens. Loss = KL(teacher || student) + 0.5 x next-token CE.
3. **New evaluations** (`evaluate.py`, `quant.py`): streaming with window attention and no sink tokens, massive
   activations, and simulated W8A8 / W6A6 / W4A16 quantization.

## Experiments (15M tokens per run)
| run | gate | trained weights | sink-free training |
|---|---|---|---|
| `base` | - | none (evaluation only) | - |
| `gate_std` | yes (lr 2e-3) | all | no |
| `nogate_sf` | no | all | yes |
| `gate_sf` (ours) | yes (lr 2e-3) | all | yes |
| `gateonly_sf` (ours) | yes (lr 5e-3) | gates only (29.5M) | yes |

Main result (window of 256 tokens, no sink tokens, WikiText-2): perplexity **694.9** (base) -> **15.25** (sink-free,
no gate) -> **14.10** (gate + sink-free, ours); gates only: 14.30. Normal perplexity stays 12.93 -> 12.98. Full
numbers: `../results/` and the report.

## How to reproduce

### A. On Kaggle (what we used: 2 x T4, about 7 hours)
1. Kaggle -> **Code -> New Notebook -> File -> Import Notebook**, upload `gated_retrofit_kaggle.ipynb`.
2. Settings: **Accelerator = GPU T4 x2**, **Internet = On**.
3. In the second cell set `MODE = "full"` (or `"quick"` for a 35-minute pipeline check on 1M tokens).
4. **Save Version -> Save & Run All (Commit)**. The notebook writes the code files, runs `selftest.py`, trains the
   4 models (two at a time, one per GPU), evaluates them and the base model, and draws the figures.
5. When it shows *Complete*: **Output** tab -> download `results_bundle.zip` (results, logs, figures, code).

The notebook already contains the quantization fix below, so a new full run gives final numbers directly.
`quant_rerun_kaggle.ipynb` is only needed to redo the quantization test on checkpoints from an older run
(attach that run's output as an input; about 15 minutes).

### B. Locally (any CUDA GPU with 10+ GB, or CPU for the tests)
```bash
pip install torch transformers==5.6.2 datasets==4.8.5 matplotlib
python selftest.py --device cuda        # 41 checks on GPU (40 on CPU: --device cpu); prints ALL SELF-TESTS PASSED
```
One training run plus its evaluation (the other runs change only the flags in the table above:
`--gate none`, `--sinkfree_prob 0`, or `--freeze_base --gate_lr 5e-3`):
```bash
python train.py --model HuggingFaceTB/SmolLM2-360M --gate elementwise --sinkfree_prob 0.5 \
    --tokens 15000000 --out runs/gate_sf --eval_after
python evaluate.py --model HuggingFaceTB/SmolLM2-360M --label base --out runs/base/results.json
python plots.py --runs runs --out figures   # figures + results_table.md / .tex
```
`evaluate.py --ckpt runs/gate_sf` re-evaluates a saved checkpoint; `--quick` uses small evaluation sets.

Tested with torch 2.11, transformers 5.6.2 and datasets 4.8.5 (on Kaggle and on a laptop). Runs are seeded (`--seed 0`).

## Files
| file | what it does |
|---|---|
| `gate.py` | `AttnOutputGate` and `retrofit_gates()`: the gate and how it is attached (main contribution code) |
| `masks.py` | sliding-window and StreamingLLM (window + sinks) attention masks |
| `train.py` | sink-free self-distillation training (closed-form KL + CE gradient to fit a 15 GB T4) |
| `evaluate.py` | perplexity, attention sinks, massive activations, streaming, quantization, zero-shot |
| `quant.py` | simulated W8A8 / W6A6 / W4A16 quantization |
| `numerics.py` | fp16 overflow guard: SmolLM2's activations reach ~2.2e4 (49k under a window mask), so the MLP runs at 1/16 scale |
| `common.py`, `data.py` | model loading / checkpoints, FineWeb-Edu and WikiText-2 data |
| `plots.py` | figures and LaTeX / markdown results tables |
| `selftest.py` | offline tests on a tiny random model (identity at init, masks, gradients, training, evaluation) |
| `build_notebook.py` | bundles the code into `gated_retrofit_kaggle.ipynb` (rebuild after editing code) |
| `build_quant_notebook.py` | builds `quant_rerun_kaggle.ipynb` |

## Notes
- A 1M-token pilot run showed the gates did not move at gate learning rate 5e-4 (mean 0.952 = init), so the full
  run uses 2e-3 and adds the gates-only run.
- The first full run's quantization numbers were wrong: one `torch.autocast` region around all evaluation suites
  cached fp16 copies of the original weights, hiding the quantized ones. `quant.py` now calls
  `torch.clear_autocast_cache()`, and `selftest.py` checks it.
