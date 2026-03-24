# Replication: "Adversarial Examples Are Not Bugs, They Are Superposition"

Partial replication of [Gorton & Lewis (2025)](https://arxiv.org/abs/2508.17456v2) for the [Second Look Research Fellowship](https://www.existentialrisklab.org/) application.

## Results

**Toy models (Sections 3.2–3.3):** Core claims replicate — superposition causally controls adversarial vulnerability, and adversarial training reduces superposition.

**Vision SAEs (Section 4):** Adapted for CIFAR-10/WRN-28-10 via RobustBench. SAE reconstruction loss shows the *opposite* of the paper's prediction (standard model reconstructs best), suggesting the proxy may be architecture-sensitive.

See `report.pdf` for full writeup.

## Quick Start
```bash
brew install miniforge  # if needed
conda init zsh          # restart terminal after

chmod +x setup.sh
./setup.sh
conda activate superposition

python 01_toy_models.py      # ~10 min, replicates Figures 2-3
python make_heatmaps.py      # ~30 sec, interference heatmaps
python 02_vision_sae.py      # ~30-60 min, SAE experiments
```

## Requirements

- M1/M2 Mac (MPS) or any machine with Python 3.11+
- No GPU required (CPU fallback works)

## Files

| File | What it does |
|---|---|
| `01_toy_models.py` | Sparsity sweep, adversarial training, correlated-features extension |
| `02_vision_sae.py` | SAE reconstruction + L0 experiments on CIFAR-10 |
| `make_heatmaps.py` | Standalone interference heatmap generation |
| `setup.sh` | Environment setup script |
| `report.pdf` | LaTeX writeup with figures |
| `report.tex` | Source for the above |
