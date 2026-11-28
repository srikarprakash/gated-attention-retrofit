# Retrofitting Gated Attention with Sink-Free Self-Distillation

Course project for *Foundations of Large Language Models* (AI60213), Group 4:
Kamarsu Srikar Prakash, Aarjav Desai, Purna Sai Anumandla, Aditya Sashikant Arakhrao.

[Qiu et al. (NeurIPS 2025)](https://arxiv.org/abs/2505.06708) add a sigmoid gate after attention and train
models **from scratch**, which removes attention sinks. We ask whether the gate can be **retrofitted** into an
already-pretrained model, [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), with a short
training run (about 15M tokens), so that the model no longer needs its first-token attention sink.

## What we add
1. **Exact-identity gate retrofit.** Gate weight 0, bias 3, output rescaled by 1/sigmoid(3), so the gated model
   is exactly the original model at step 0.
2. **Sink-free self-distillation.** A frozen copy of the model (teacher) sees a sliding window plus 4 sink tokens;
   the trainable student sees only the window. Loss = KL(teacher || student) + 0.5 x next-token cross-entropy.
3. **New evaluations.** Streaming with window attention and no sink tokens, massive activations, and simulated
   W8A8 / W6A6 / W4A16 quantization.

## Main results (WikiText-2, one seed per configuration)
Window-only perplexity: 4,096-token texts, 256-token sliding window, no sink tokens. Lower is better.

| Configuration | Full-attention PPL | Window-only PPL | Window + 4 sinks PPL | Sink heads (%) | Max \|h\| |
|---|---|---|---|---|---|
| Base SmolLM2-360M | 12.93 | 694.87 | 13.23 | 49.6 | 21,267 |
| Gate, normal fine-tuning | 12.95 | 660.17 | 13.26 | 49.6 | 21,073 |
| Sink-free FT, no gate | 12.97 | 15.25 | 13.18 | 38.8 | 20,486 |
| **Gate + sink-free FT (ours)** | 12.98 | **14.10** | 13.20 | 42.5 | 20,665 |
| **Gates only + sink-free (ours)** | 13.07 | 14.30 | 13.28 | 28.1 | 21,730 |

- Sink-free self-distillation does most of the work (694.87 to 15.25); the gate lowers it a further 7.5%.
- A gate trained with normal fine-tuning does not change the sinks.
- Training only the 29.5M gate parameters, with the base model frozen, also works (14.30).
- Sinks are reduced, not removed; massive activations remain, and quantization is not meaningfully improved.
- Full-attention perplexity and zero-shot accuracy (ARC-Easy, HellaSwag, LAMBADA) are unchanged.

## Repository layout
| Path | Contents |
|---|---|
| `code/` | All source code, with its own [README](code/README.md) on how to run it |
| `gated_retrofit_kaggle.ipynb` | Kaggle notebook that runs the whole pipeline (built by `code/build_notebook.py`) |
| `quant_rerun_kaggle.ipynb` | Kaggle notebook that re-runs only the quantization test on saved checkpoints |
| `results/kaggle_quantfix/` | **Final results**: `runs/*/results.json`, training logs, figures |
| `results/kaggle_full/` | The full Kaggle run with its logs (its quantization numbers are superseded by `kaggle_quantfix`) |
| `results/kaggle_bundle_1/` | A 1M-token pilot run |

Model checkpoints are not included (too large for GitHub); the notebook re-creates them.

## Reproduce
See [code/README.md](code/README.md). Short version: import `gated_retrofit_kaggle.ipynb` into Kaggle, choose
GPU T4 x2 with Internet on, set `MODE = "full"`, and run it (about 7 hours). Locally,
`python code/selftest.py --device cpu` runs the offline checks.
