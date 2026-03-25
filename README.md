# Replication: "Adversarial Examples Are Not Bugs, They Are Superposition"

Partial replication of [Gorton & Lewis (2025)](https://arxiv.org/abs/2508.17456v2) for the [Second Look Research Fellowship](https://www.existentialrisklab.org/) application.

## Quick Start

```bash
brew install miniforge    # if needed
conda init zsh            # restart terminal after

chmod +x setup.sh
./setup.sh
conda activate superposition

python run_all.py         # toy model experiments + all plots
python 02_vision_sae.py   # SAE experiments (CIFAR-10, RobustBench)
```

## Results

### Toy Models (Sections 3.2–3.3)

Core claims replicate. Adversarial training consistently reduces superposition (Panel A), and vulnerability increases with superposition level (Panel B), with a dip at the antipodal regime (~2 features/dim).

![Figure 2 replication](results/toy_models/figure2_replication.png)

Interference heatmaps confirm sparse models develop denser off-diagonal structure in W⊤W, consistent with superposition enabling adversarial attacks via feature interference.

![Interference heatmaps](results/toy_models/interference_heatmaps.png)

### Extension: Block-Correlated Features

The paper uses independently sparse features. I test whether the superposition–vulnerability link holds under block-correlated activations (groups of features that co-activate), which better approximate real networks.

![Correlated features extension](results/toy_models/extension_correlated.png)

### Vision SAEs (Section 4)

Adapted the paper's SAE experiment for CIFAR-10 using WideResNet-28-10 models from RobustBench. Result shows the **opposite** of the paper's prediction: standard models achieve lower reconstruction MSE than robust models. This likely reflects an architecture/hookpoint mismatch (paper uses ResNet18 on ImageNet) or a confound in the SAE-loss proxy.

![SAE reconstruction](results/vision/sae_reconstruction_vs_robustness.png)

### Summary

| Claim | Expected | Observed |
|---|---|---|
| Sparsity → superposition → vulnerability | Monotonic increase | ✅ Confirmed |
| Adversarial training reduces superposition | FPD drops | ✅ Confirmed |
| Antipodal dip in vulnerability | Dip at FPD ≈ 2 | ✅ Confirmed |
| Robust models → lower SAE loss | Lower MSE at same k | Inconclusive |

## Files

| File | What it does |
|---|---|
| `run_all.py` | Sparsity sweep, adversarial training, heatmaps, correlated-features extension |
| `02_vision_sae.py` | SAE reconstruction + L0 experiments on CIFAR-10 |
| `setup.sh` | Environment setup script |
| `report.pdf` | LaTeX writeup with figures |
| `report.tex` | Source for the above |

## Requirements

- M1/M2 Mac (MPS) or any machine with Python 3.11+
- No GPU required (CPU fallback works)
