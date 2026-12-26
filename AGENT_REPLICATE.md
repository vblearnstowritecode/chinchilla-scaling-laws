# Agent Replication Guide: `chinchilla-scaling-laws`

Exact steps to verify the scaling-law FLOP math locally and reproduce the 4-model fixed-compute (`0.36 PetaFLOP`) WikiText-103 race.

## Prerequisites & Hardware

- **Local unit tests:** Python 3.10+, CPU only.
- **Full GPU race:** 1× NVIDIA Tesla T4 (16 GB VRAM) or better (Colab T4 / L4 / A100). Total runtime on T4: ~22 minutes (`0.64` Colab compute units) across all 4 models.
- **Dataset:** `WikiText-103` (downloaded automatically via Hugging Face `datasets`), trained with a `4,096`-token BPE tokenizer (`tokenizers`), evaluated on `323,515` unseen validation tokens.

## Environment Setup

```bash
pip install -q torch datasets tokenizers matplotlib
```

(`train_chinchilla_race.py` also auto-installs missing packages on startup.)

## Local Verification (CPU)

Run all 5 FLOP and scaling-law math unit tests:

```bash
python test_scaling_math.py
```

## Full GPU Experiment

Train all 4 GPT models (`0.89M`, `1.78M`, `3.71M`, `10.33M` params with RoPE + GQA + RMSNorm + MLP) at `C = 6 * N * D = 0.36 PF` and regenerate `chinchilla_scaling_curve.png`:

```bash
python train_chinchilla_race.py
```

## Key File Map

- `test_scaling_math.py` — 5 CPU unit tests for `C = 6ND`, token budgets, and IsoFLOP calculations.
- `train_chinchilla_race.py` — Self-contained 4-model pretraining race, unseen WikiText-103 evaluation, and chart generator.
- `chinchilla_scaling_curve.png` — 2-panel chart (Loss vs. Compute and IsoFLOP U-Curve).
